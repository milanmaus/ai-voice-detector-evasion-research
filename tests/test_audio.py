"""End-to-end audio checks use generated signals only."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import augment_speech as aug
from demo import demo_wav


class AudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.wav"
        self.source.write_bytes(demo_wav())

    def render(self, mode, seed):
        target = self.root / "output" / "test.wav"
        with self.assertLogs("augment_speech", "INFO") as logs:
            result = aug.main([
                "--input", str(self.source), "--output", str(target),
                "--ir-dir", str(self.root / "empty"), "--mode", mode,
                "--seed", str(seed),
            ])
        self.assertEqual(result, 0)
        self.assertIn(f"Seed: {seed}", "\n".join(logs.output))
        self.assertEqual(sf.info(target).subtype, "PCM_16")
        samples, rate = sf.read(target)
        self.assertEqual(rate, 24000)
        self.assertEqual(samples.shape, (4 * rate,))
        self.assertTrue(np.isfinite(samples).all())
        self.assertLessEqual(np.max(abs(samples)), 1.0)
        self.assertGreater(np.max(abs(samples)), .01)
        return samples

    def test_all_modes_transform_audio_and_keep_timing(self):
        original, _ = sf.read(self.source)
        for mode in "ABC":
            with self.subTest(mode=mode):
                output = self.render(mode, 42)
                self.assertFalse(np.array_equal(output, original))
                np.testing.assert_array_equal(output, self.render(mode, 42))

    def test_different_seeds_change_dropouts(self):
        self.assertFalse(np.array_equal(self.render("C", 0), self.render("C", 1)))

    def test_stereo_downmix(self):
        stereo = np.column_stack([np.ones(100) * .5, np.zeros(100)])
        sf.write(self.source, stereo, 16000)
        samples, rate = aug.load_audio_mono(self.source)
        self.assertEqual(rate, 16000)
        np.testing.assert_allclose(samples, np.full(100, .25))

    def test_recorded_impulse_response(self):
        directory = self.root / "responses"
        directory.mkdir()
        impulse = np.zeros(480, dtype=np.float32)
        impulse[0], impulse[240] = 1, .5
        sf.write(directory / "room.wav", impulse, 24000)
        audio = np.zeros(2400, dtype=np.float32)
        audio[0] = 1
        output = aug.apply_room_impulse_response(
            audio, 24000, directory, aug.make_rng(42))
        self.assertEqual(len(output), len(audio))
        self.assertAlmostEqual(output[240] / output[0], .5, places=3)

    def test_short_clips(self):
        audio = np.full(63, .3, dtype=np.float32)
        gated = aug.apply_spectral_gate(audio, 16000)
        noisy = aug.add_pink_noise_to_speech(audio, 16000, 25, -40, aug.make_rng(3))
        self.assertEqual(gated.shape, audio.shape)
        self.assertEqual(noisy.shape, audio.shape)

    def test_silence_has_no_speech_mask(self):
        audio = np.zeros(1700, dtype=np.float32)
        self.assertFalse(aug.active_sample_mask(audio, 16000, 30, -40).any())

    def test_codec_fallback_still_returns_audio(self):
        audio, rate = aug.load_audio_mono(self.source)
        with patch.object(aug, "_codec_via_torchaudio", side_effect=ImportError), \
             patch.object(aug, "_codec_via_soundfile", side_effect=RuntimeError), \
             self.assertLogs("augment_speech", "WARNING"):
            result = aug.apply_codec_simulation(audio, rate)
        self.assertEqual(result.shape, audio.shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertFalse(np.allclose(result, audio))

    def test_prevent_overwriting_input(self):
        original = self.source.read_bytes()
        with self.assertLogs("augment_speech", "ERROR"):
            result = aug.main(["--input", str(self.source), "--output", str(self.source),
                               "--mode", "B"])
        self.assertEqual(result, 1)
        self.assertEqual(original, self.source.read_bytes())

    def test_invalid_parameters(self):
        for flag, value in [("--seed", "-1"), ("--rt60", "0"),
                            ("--wet-mix", "nan"), ("--packet-drop-prob", "1.1")]:
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                aug.parse_args(["--input", "in.wav", "--output", "out.wav",
                                "--mode", "B", flag, value])
            self.assertEqual(error.exception.code, 2)
