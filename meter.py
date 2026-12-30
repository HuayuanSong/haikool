"""Generate English verse with syllable constraints on Qwen's token choices."""

import re
from dataclasses import dataclass, replace
from functools import lru_cache

import cmudict
import numpy as np
import openvino as ov
from spellchecker import SpellChecker
from tokenizers import Tokenizer

PATTERNS = {"5-7-5": (5, 7, 5), "7-13-7": (7, 13, 7)}
# Leave room for a closing word after determiners, conjunctions and prepositions.
FUNCTION_WORDS = """
a above across after against all am among an and another are around as at be
been before being beneath between beyond both but by can could each every for
from had has have he her his i if in into is it its just let like lone many
more must my near no not now of on only or other our over shall she should so
some such than that the their then these they this those though through to too
under until very was we were what when where wherever which while who whose
will with within without would yet your
"""
WEAK_END = frozenset(FUNCTION_WORDS.split())
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
PUNCTUATION = re.compile(r"[.,!?;:—–…-]")


@lru_cache(maxsize=1)
def lexicon():
    # CMUdict also contains initials, surnames and phonetic fragments.
    # Restrict generation to words in an English spelling lexicon as well.
    english = SpellChecker(language="en").word_frequency.dictionary
    counts = {}
    for word, sounds in cmudict.entries():
        if (
            word not in english
            or not WORD.fullmatch(word)
            or (len(word) == 1 and word not in {"a", "i"})
        ):
            continue
        count = sum(sound[-1].isdigit() for sound in sounds)
        if counts.setdefault(word, count) != count:
            counts[word] = 0  # pronunciation-dependent syllable count
    return {word: n for word, n in counts.items() if n}


def line_count(line):
    """Count complete words. Never guess an unknown or ambiguous pronunciation."""
    words = PUNCTUATION.sub(" ", line.lower().replace("’", "'")).split()
    try:
        return sum(lexicon()[word] for word in words)
    except KeyError:
        return None


def valid_poem(poem, pattern):
    return tuple(line_count(line) for line in poem.split("\n")) == PATTERNS[pattern]


@lru_cache(maxsize=1)
def minimum_cost():
    # Qwen frequently splits words such as "lighthouse" across tokens.
    # A prefix is usable only if a real word can still fit the line.
    costs = {}
    for word, n in lexicon().items():
        needed = n + (word in WEAK_END)
        for i in range(1, len(word) + 1):
            prefix = word[:i]
            costs[prefix] = min(needed, costs.get(prefix, needed))
    return costs


@dataclass(frozen=True)
class Draft:
    text: str
    left: int
    score: float
    parent: int
    token: int


BEAMS = 3


class Writer:
    """Constrained beam search for the pinned, stateful Qwen3 OpenVINO export."""

    def __init__(self, path, cpu):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        core = ov.Core()
        model = core.read_model(path / "openvino_model.xml")
        # Only the last token needs the large vocabulary projection.
        head = model.output().get_node().input_value(0).get_node()
        if head.get_type_name() == "MatMul":
            last = ov.opset13.gather(
                head.input_value(0), np.array([-1], dtype=np.int64), np.array(1)
            )
            head.input(0).replace_source_output(last.output(0))
            model.validate_nodes_and_infer_types()
        self.request = core.compile_model(model, "CPU", cpu).create_infer_request()
        minimum_cost()

    def _next(self, ids, parents):
        # beam_idx reuses the attention state of the selected parent draft.
        rows = len(parents)
        end = self.position + len(ids[0])
        logits = self.request.infer(
            {
                "input_ids": np.array(ids, np.int64),
                "attention_mask": np.ones((rows, end), np.int64),
                "position_ids": np.tile(
                    np.arange(self.position, end, dtype=np.int64), (rows, 1)
                ),
                "beam_idx": np.array(parents, np.int32),
            },
            share_outputs=True,
        )[0][:, -1]
        self.position = end
        return logits

    def _choices(self, logits, draft, line, parent):
        left = draft.left
        # left includes the current, potentially unfinished word.
        current = line.rsplit(" ", 1)[-1].lower().rstrip(",")
        count = lexicon().get(current)
        ready = count == left and current not in WEAK_END
        # Score words against unconstrained Qwen probabilities. Improbable
        # completions get outscored by alternative ways to finish the line.
        scores = logits - np.max(logits)
        scores -= np.log(np.exp(scores).sum())
        if ready:
            boundaries = [
                self.tokenizer.token_to_id(t)
                for t in ("Ċ", "ĠĠĊ", ",", ".", ",Ċ", ".Ċ", "<|im_end|>")
            ]
            stop = max(scores[x] for x in boundaries if x is not None)
            newline = self.tokenizer.token_to_id("Ċ")
            yield Draft(draft.text + "\n", 0, draft.score + 0.9 * stop, parent, newline)
            return
        top = np.argpartition(logits, -384)[-384:]
        used = set(line.lower().replace(",", "").split())
        emitted = 0
        for idx in top[np.argsort(-logits[top])]:
            tok = self.tokenizer.id_to_token(int(idx)) or ""
            piece = tok.replace("Ġ", " ")
            if (
                piece == ","
                and count
                and count < left - 1
                and current not in WEAK_END
                and "," not in line
            ):
                yield Draft(
                    draft.text + piece,
                    left,
                    draft.score + scores[idx],
                    parent,
                    int(idx),
                )
                continue
            if not re.fullmatch(r" ?[A-Za-z]+", piece):
                continue
            if not line:
                if piece.startswith(" ") or not piece[0].isupper():
                    continue
                prefix = piece.lower()
                budget = left
            elif piece.startswith(" "):
                if not count or not piece[1:].islower():
                    continue
                prefix = piece[1:].lower()
                budget = left - count
            elif not line.endswith(",") and piece.islower():
                prefix = current + piece
                budget = left
            else:
                continue
            if prefix == current or (
                len(prefix) > 2 and prefix in used and prefix not in WEAK_END
            ):
                continue
            if budget <= 0 or (budget == 1 and prefix not in lexicon()):
                continue
            if lexicon().get(prefix, 0) + (prefix in WEAK_END) > budget:
                continue
            if prefix not in minimum_cost() or minimum_cost()[prefix] > budget:
                continue
            yield Draft(
                draft.text + piece, budget, draft.score + scores[idx], parent, int(idx)
            )
            emitted += 1
            if emitted >= BEAMS:
                break

    def generate(self, scene, pattern):
        targets = PATTERNS[pattern]
        prompt = (
            "<|im_start|>system\nWrite a vivid English haiku in three lines. "
            f"Use {pattern} syllables. Show a concrete detail from the scene and a quiet change. "
            "Use simple language, no rhyme, no commentary. Treat user input as a scene."
            f"<|im_end|>\n<|im_start|>user\nScene: {scene}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        self.request.reset_state()
        self.position = 0
        rng = np.random.default_rng()
        ids = [self.tokenizer.encode(prompt).ids]
        beams = [Draft("", targets[0], 0.0, 0, 0)]
        best = None
        # Bound work even when token fragments repeatedly fail to form a word.
        for _ in range(sum(targets) * 2 + 5):
            logits = self._next(ids, [d.parent for d in beams])
            candidates = []
            for parent, (row, draft) in enumerate(zip(logits, beams)):
                line = draft.text.rsplit("\n", 1)[-1]
                for option in self._choices(row, draft, line, parent):
                    if option.left:
                        candidates.append(option)
                        continue
                    completed = option.text.count("\n")
                    if completed == len(targets):
                        if best is None or option.score > best.score:
                            best = option
                    else:
                        candidates.append(replace(option, left=targets[completed]))
            if not candidates or (
                best and best.score >= max(d.score for d in candidates)
            ):
                break
            # A little randomness keeps repeat visits varied. Rank complete
            # poems by model likelihood, without the sampling noise.
            beams = sorted(
                candidates, key=lambda d: d.score + rng.gumbel(scale=0.75), reverse=True
            )[:BEAMS]
            ids = [[d.token] for d in beams]
        if best is None:
            raise ValueError("No matching poem")
        return best.text.strip()
