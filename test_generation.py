"""Small offline regression tests. No downloads or inference required."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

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

    def test_illustration_uses_one_denoising_pass(self):
        artist = g.Illustrator.__new__(g.Illustrator)
        artist._encode = Mock(return_value=(None, None))
        artist.signal, artist.noise = g._lcm_coefficients()
        artist.unet = Mock(side_effect=lambda inputs: [np.zeros_like(inputs["sample"])])
        pixels = np.zeros((1, 3, 384, 576), dtype=np.float32)
        pixels[:, 0] = 1
        artist.decoder = Mock(return_value=[pixels])

        image = artist.draw("A red sail")

        self.assertEqual(image.size, (576, 384))
        artist.unet.assert_called_once()
        inputs = artist.unet.call_args.args[0]
        self.assertEqual(inputs["sample"].shape, (1, 4, 48, 72))
        self.assertEqual(inputs["timestep"].item(), 999)
        latent = artist.decoder.call_args.args[0][0]
        np.testing.assert_allclose(latent, inputs["sample"] / artist.signal)

    def test_lcm_coefficients(self):
        signal, noise = g._lcm_coefficients()
        self.assertAlmostEqual(float(noise / signal), 14.6146, places=3)
        self.assertAlmostEqual(float(noise**2 + signal**2), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
