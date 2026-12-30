"""Regression cases for both English verse forms, without model downloads."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import generation as g
from meter import PATTERNS, Draft, Writer, line_count, valid_poem

EXAMPLES = json.loads((Path(__file__).parent / "assets/examples.json").read_text())
LIGHTHOUSE = """A red lighthouse stands alone
A white sail meets the blue sky at sunset
Silent waves whisper in the dusk"""


class MeterTests(unittest.TestCase):
    def test_examples_are_exact(self):
        for example in EXAMPLES:
            self.assertTrue(valid_poem(example["poem"], "5-7-5"))
            self.assertTrue(valid_poem(example["longPoem"], "7-13-7"))
            self.assertFalse(valid_poem(example["longPoem"], "5-7-5"))
            self.assertFalse(valid_poem(example["poem"], "7-13-7"))

    def test_rejects_bad_meter_even_with_three_lines(self):
        self.assertEqual(list(map(line_count, LIGHTHOUSE.splitlines())), [7, 10, 8])
        for pattern in PATTERNS:
            self.assertFalse(valid_poem(LIGHTHOUSE, pattern))

    def test_uncertain_counts_do_not_pass(self):
        for text in ("unlistedwordxyz", "fire", "2026", "☃", "a red 3"):
            self.assertIsNone(line_count(text))
        self.assertEqual(line_count("A single ripple—"), 5)

    def test_wrong_form_retried_before_illustration(self):
        for pattern, key in [("5-7-5", "poem"), ("7-13-7", "longPoem")]:
            with (
                patch.object(g, "_model_state", "ready"),
                patch.object(g, "_writer") as writer,
                patch.object(g, "_sdxl_job") as submit,
            ):
                good = EXAMPLES[0][key]
                writer.return_value.generate.side_effect = [LIGHTHOUSE, good]
                poem, _ = g.compose("Lake", "Japanese", pattern=pattern)
                self.assertEqual(poem, good)
                writer.return_value.generate.assert_called_with("Lake", pattern)
                submit.assert_called_once_with(good, "Japanese", None)

    def test_invalid_meter_never_reaches_an_illustrator(self):
        with (
            patch.object(g, "_model_state", "ready"),
            patch.object(g, "_writer") as writer,
            patch.object(g, "_sdxl_job") as submit,
            patch.object(g, "_artist") as artist,
        ):
            writer.return_value.generate.return_value = LIGHTHOUSE
            with self.assertRaises(ValueError):
                g.compose("Lake", "Japanese", pattern="7-13-7")
            with self.assertRaises(ValueError):
                g.create("Lake", "default")
            submit.assert_not_called()
            artist.assert_not_called()
            self.assertEqual(g.availability(), "ready")

    def test_unknown_form_stops_before_inference(self):
        with patch.object(g, "_writer") as writer, self.assertRaises(ValueError):
            g.write_haiku("Lake", "7-7-7")
        writer.assert_not_called()


class DecodingTests(unittest.TestCase):
    def setUp(self):
        self.writer = Writer.__new__(Writer)
        self.writer.tokenizer = Mock()

    def choices(self, text, left, tokens):
        # Earlier tokens have greater probability, even when they break meter.
        self.writer.tokenizer.id_to_token.side_effect = dict(enumerate(tokens)).get
        self.writer.tokenizer.token_to_id.side_effect = {"Ċ": 0}.get
        scores = -np.arange(512, dtype=np.float32)
        draft = Draft(text, left, 0.0, 0, 0)
        return list(self.writer._choices(scores, draft, text, 0))

    def test_skip_overlong_and_unfinished_final_words(self):
        choices = self.choices("A red lighthouse", 3, ["Ġglowing", "Ġthe", "Ġstands"])
        self.assertEqual([x.text for x in choices], ["A red lighthouse stands"])

    def test_line_break_forced_at_exact_count(self):
        choices = self.choices("A red lighthouse stands", 1, ["Ġalone"])
        self.assertEqual([x.text for x in choices], ["A red lighthouse stands\n"])
        self.assertEqual(choices[0].left, 0)

    def test_whole_word_pronunciation_across_tokens(self):
        choices = self.choices("A red light", 3, ["house"])
        self.assertEqual(choices[0].text, "A red lighthouse")
        self.assertEqual(line_count(choices[0].text), 4)
