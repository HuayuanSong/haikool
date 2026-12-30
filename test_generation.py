"""Small offline regression tests. No downloads or inference required."""

import unittest
from unittest.mock import patch

import generation as g

VERSE = "A single ripple—\nthe boatman pulls the red sun\ninto a thin line."


class GenerationTests(unittest.TestCase):
    def test_startup_and_busy_never_queue_a_second_generation(self):
        with patch.object(g, "_model_state", "loading"):
            self.assertEqual(g.availability(), "loading")
        with patch.object(g, "_model_state", "ready"):
            self.assertEqual(g.availability(), "ready")
            with g.MODEL_LOCK, patch.object(g, "write_haiku") as writer:
                self.assertEqual(g.availability(), "busy")
                with self.assertRaises(RuntimeError):
                    g.create("Trees", "default")
                writer.assert_not_called()
            self.assertEqual(g.availability(), "ready")

    def test_bad_request_stops_before_models(self):
        with patch.object(g, "_writer") as writer:
            for scene, style in [
                (" ", "default"),
                ("x" * 501, "Japanese"),
                ("rain", "invalid"),
            ]:
                with self.assertRaises(ValueError):
                    g.create(scene, style)
            writer.assert_not_called()

    def test_labeled_and_slash_separated_poems(self):
        for text in (
            "Haiku:\n" + VERSE,
            VERSE.replace("\n", " / "),
            "<think>draft</think>\n" + VERSE,
        ):
            self.assertEqual(g._poem_lines(text), VERSE)

    def test_bad_line_count_retried(self):
        with patch.object(g, "_writer") as writer:
            writer.return_value.generate.side_effect = ["One line", VERSE]
            self.assertEqual(g.write_haiku("Lake"), VERSE)
            self.assertEqual(writer.return_value.generate.call_count, 2)

    def test_no_prepared_poem_for_invalid_output(self):
        with patch.object(g, "_writer") as writer, patch.object(g, "_artist") as artist:
            writer.return_value.generate.return_value = "No poem"
            with self.assertRaises(ValueError):
                g.create("lake", "Japanese")
            artist.assert_not_called()

    def test_styles_include_scene_and_poem(self):
        with (
            patch.object(g, "write_haiku", return_value=VERSE),
            patch.object(g, "_artist") as artist,
        ):
            for style, description in g.STYLES.items():
                poem, image = g.create("Spring in Kyoto", style)
                self.assertEqual(poem, VERSE)
                self.assertIs(image, artist.return_value.draw.return_value)
                prompt = artist.return_value.draw.call_args.args[0]
                self.assertIn(description, prompt)
                self.assertIn("Spring in Kyoto", prompt)
                self.assertIn("boatman", prompt)

    def test_image_error_keeps_new_poem(self):
        with (
            patch.object(g, "write_haiku", return_value=VERSE),
            patch.object(g, "_artist", side_effect=RuntimeError),
            self.assertLogs(g.LOG),
        ):
            self.assertEqual(g.create("Lake", "oil painting"), (VERSE, None))

    def test_two_step_scheduler(self):
        a, b, c = g._noise_schedule()
        self.assertAlmostEqual(a, 14.6146, places=3)
        self.assertAlmostEqual(b, 1.6129, places=3)
        self.assertEqual(c, 0)


if __name__ == "__main__":
    unittest.main()
