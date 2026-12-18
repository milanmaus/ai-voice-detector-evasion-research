#!/usr/bin/env python3
"""Multi-stage data augmentation framework for speech signals.

Applies one of three fixed transformation chains to a mono waveform:

    Mode A (Acoustic Enhancement & Compression):
        1. Room simulation via impulse-response convolution
           (audiomentations ApplyImpulseResponse, IRs from a local directory).
        2. MP3 compression at a chosen bitrate (default 128 kbps).
        3. Spectral gating (scipy.signal.stft/istft) attenuating time-frequency
           bins below a dB threshold.

    Mode B (Codec Simulation):
        1. Synthetic reverberation (exponentially decaying noise IR).
        2. Lossy communications-codec round trip (Opus / Ogg Vorbis).

    Mode C (Channel Distortion Simulation):
        1. Constant low-amplitude static room tone.
        2. Pink noise layered over the non-silent segments.
        3. Packet loss: random zeroing of ultra-short micro-frames.

Usage:
    python augment_speech.py --input in.wav --output out.wav --mode A
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import random
import sys
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal
import soundfile as sf

log = logging.getLogger("augment_speech")

IR_AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".aiff")
MP3_BITRATES = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128,
                144, 160, 192, 224, 256, 320]
EPS = 1e-12

# A stage maps (samples, sample_rate) -> samples. Every stage preserves
# length and sample rate; the chain runner re-clips after each stage.
Stage = Callable[[np.ndarray, int], np.ndarray]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def resolve_seed(seed: Optional[int]) -> int:
    """Return the given seed, or draw a fresh explicit one so the run can
    always be reproduced later."""
    if seed is not None and seed < 0:
        raise ValueError("Seed must be a non-negative integer.")
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    return seed


def make_rng(seed: int) -> np.random.Generator:
    """Build the chain RNG and seed the global RNGs used by third-party
    transforms (audiomentations picks IR files via the random module)."""
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_audio_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Decode a local recording and downmix its channels to mono."""
    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        # Keep support for additional input formats on existing Torch installs.
        try:
            import torchaudio
            waveform, sample_rate = torchaudio.load(str(path))
            samples = waveform.numpy().T
        except Exception:
            raise ValueError("Cannot decode this file. Try a PCM WAV recording.") from error
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Audio must contain finite, non-empty samples.")
    channels = samples.shape[1]
    if channels > 1:
        log.info("Downmixing %d channels to mono", channels)
        samples = samples.mean(axis=1)
    else:
        samples = samples[:, 0] if samples.ndim > 1 else samples
    return np.clip(samples.astype(np.float32), -1.0, 1.0), int(sample_rate)


def save_audio(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write a mono float array to a 16-bit PCM wav file."""
    samples = np.clip(samples, -1.0, 1.0).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, sample_rate, format="WAV", subtype="PCM_16")


def match_length(samples: np.ndarray, target_length: int) -> np.ndarray:
    """Trim or zero-pad so codec/convolution stages preserve duration."""
    if len(samples) >= target_length:
        return samples[:target_length]
    return np.pad(samples, (0, target_length - len(samples)))


# ---------------------------------------------------------------------------
# Signal generators
# ---------------------------------------------------------------------------

def generate_pink_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Pink (1/f) noise via spectral shaping of white noise, peak-normalized."""
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(num_samples)
    shaping = np.ones_like(frequencies)
    shaping[1:] = 1.0 / np.sqrt(frequencies[1:])
    pink = np.fft.irfft(spectrum * shaping, n=num_samples)
    return (pink / (np.max(np.abs(pink)) + EPS)).astype(np.float32)


def generate_room_tone(num_samples: int, sample_rate: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Static room tone: low-frequency rumble plus faint broadband hiss."""
    rumble = rng.standard_normal(num_samples)
    b, a = scipy.signal.butter(2, 400.0 / (sample_rate / 2.0), btype="low")
    rumble = scipy.signal.lfilter(b, a, rumble)
    hiss = rng.standard_normal(num_samples)
    tone = 0.7 * rumble / (np.std(rumble) + EPS) + 0.3 * hiss
    return (tone / (np.max(np.abs(tone)) + EPS)).astype(np.float32)


def generate_synthetic_ir(sample_rate: int, rt60_seconds: float,
                          rng: np.random.Generator) -> np.ndarray:
    """Exponentially decaying noise burst approximating a room impulse response."""
    length = max(int(sample_rate * rt60_seconds * 1.5), 1)
    t = np.arange(length) / sample_rate
    # ln(10^(60/20)) = 6.908: amplitude decays by 60 dB over rt60 seconds.
    envelope = np.exp(-6.908 * t / rt60_seconds)
    ir = rng.standard_normal(length) * envelope
    return (ir / (np.max(np.abs(ir)) + EPS)).astype(np.float32)


# ---------------------------------------------------------------------------
# Shared analysis helpers
# ---------------------------------------------------------------------------

def active_sample_mask(samples: np.ndarray, sample_rate: int,
                       frame_ms: float, silence_threshold_db: float) -> np.ndarray:
    """Boolean per-sample mask of non-silent regions (frame RMS above dBFS threshold)."""
    frame_length = max(int(sample_rate * frame_ms / 1000.0), 1)
    num_frames = int(np.ceil(len(samples) / frame_length))
    padded = np.pad(samples, (0, num_frames * frame_length - len(samples)))
    frames = padded.reshape(num_frames, frame_length)
    frame_rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + EPS)
    frame_active = frame_rms_db > silence_threshold_db
    return np.repeat(frame_active, frame_length)[:len(samples)]


# ---------------------------------------------------------------------------
# Stages: Configuration A
# ---------------------------------------------------------------------------

def apply_room_impulse_response(samples: np.ndarray, sample_rate: int,
                                ir_dir: Path, rng: np.random.Generator,
                                wet_mix: float = 1.0) -> np.ndarray:
    """Convolve with a real impulse response from ir_dir; fall back to a
    synthetic IR (with a warning) when the directory has no audio files.
    wet_mix blends the convolved signal with the dry input (1.0 = fully wet)."""
    ir_files: List[Path] = []
    if ir_dir.is_dir():
        ir_files = sorted(p for p in ir_dir.rglob("*")
                          if p.is_file() and p.suffix.lower() in IR_AUDIO_EXTENSIONS)
    if ir_files:
        from audiomentations import ApplyImpulseResponse
        transform = ApplyImpulseResponse(ir_path=ir_files, p=1.0)
        log.info("Applying impulse response from %s (%d file(s)), wet mix %.2f",
                 ir_dir, len(ir_files), wet_mix)
        wet = transform(samples=samples, sample_rate=sample_rate)
    else:
        log.warning("No impulse responses found in %s; using a synthetic IR "
                    "instead. Place .wav IRs there for real room simulation.",
                    ir_dir)
        ir = generate_synthetic_ir(sample_rate, rt60_seconds=0.4, rng=rng)
        wet = scipy.signal.fftconvolve(samples, ir)[:len(samples)]
        peak = np.max(np.abs(wet)) + EPS
        wet = (wet / peak * (np.max(np.abs(samples)) + EPS))
    wet = match_length(wet, len(samples))
    return ((1.0 - wet_mix) * samples + wet_mix * wet).astype(np.float32)


def apply_mp3_compression(samples: np.ndarray, sample_rate: int,
                          bitrate_kbps: int = 128) -> np.ndarray:
    """MP3 encode/decode round trip at a fixed bitrate via audiomentations."""
    from audiomentations import Mp3Compression

    last_error: Optional[Exception] = None
    for backend in ("fast-mp3-augment", "lameenc", "pydub"):
        try:
            transform = Mp3Compression(min_bitrate=bitrate_kbps,
                                       max_bitrate=bitrate_kbps,
                                       backend=backend, p=1.0)
            out = transform(samples=samples, sample_rate=sample_rate)
            log.info("MP3 compression at %d kbps (backend=%s)",
                     bitrate_kbps, backend)
            return match_length(out, len(samples))
        except Exception as error:  # backend not installed / unsupported name
            last_error = error
    raise RuntimeError(
        "Mp3Compression failed on all backends; install 'fast-mp3-augment' "
        "(recommended), 'lameenc', or pydub+ffmpeg"
    ) from last_error


def apply_spectral_gate(samples: np.ndarray, sample_rate: int,
                        threshold_db: float = -45.0,
                        attenuation_db: float = -30.0,
                        nperseg: int = 1024) -> np.ndarray:
    """Attenuate STFT bins whose magnitude falls below threshold_db
    (relative to the loudest bin) by attenuation_db."""
    nperseg = min(nperseg, len(samples))
    noverlap = nperseg * 3 // 4
    _, _, stft_matrix = scipy.signal.stft(samples, fs=sample_rate,
                                          nperseg=nperseg, noverlap=noverlap)
    magnitude = np.abs(stft_matrix)
    magnitude_db = 20.0 * np.log10(magnitude / (magnitude.max() + EPS) + EPS)
    floor_gain = 10.0 ** (attenuation_db / 20.0)
    gain = np.where(magnitude_db >= threshold_db, 1.0, floor_gain)
    # Average the gain over neighboring frames to soften gate transitions
    # and reduce musical-noise artifacts.
    kernel = np.ones((1, 3)) / 3.0
    gain = scipy.signal.convolve2d(gain, kernel, mode="same", boundary="symm")
    _, gated = scipy.signal.istft(stft_matrix * gain, fs=sample_rate,
                                  nperseg=nperseg, noverlap=noverlap)
    log.info("Spectral gate: threshold %.1f dB, attenuation %.1f dB",
             threshold_db, attenuation_db)
    return match_length(gated.astype(np.float32), len(samples))


# ---------------------------------------------------------------------------
# Stages: Configuration B
# ---------------------------------------------------------------------------

def apply_synthetic_reverb(samples: np.ndarray, sample_rate: int,
                           rt60_seconds: float, wet_mix: float,
                           rng: np.random.Generator) -> np.ndarray:
    """Mix in a convolution reverb tail built from a synthetic decaying-noise IR."""
    ir = generate_synthetic_ir(sample_rate, rt60_seconds, rng)
    wet = scipy.signal.fftconvolve(samples, ir)[:len(samples)]
    wet = wet / (np.max(np.abs(wet)) + EPS) * (np.max(np.abs(samples)) + EPS)
    log.info("Synthetic reverb: RT60 %.2f s, wet mix %.2f", rt60_seconds, wet_mix)
    return ((1.0 - wet_mix) * samples + wet_mix * wet).astype(np.float32)


def apply_codec_simulation(samples: np.ndarray, sample_rate: int,
                           bitrate_kbps: int = 24) -> np.ndarray:
    """Lossy communications-codec round trip.

    Tries, in order:
      1. torchaudio AudioEffector with Opus, then Vorbis (needs ffmpeg libs);
      2. soundfile OGG/Vorbis in-memory round trip (bundled libsndfile);
      3. band-limiting and mu-law quantization scaled by bitrate.
    """
    original_length = len(samples)

    try:
        decoded = _codec_via_torchaudio(samples, sample_rate, bitrate_kbps)
        log.info("Codec simulation via torchaudio AudioEffector (Opus/Vorbis)")
        return match_length(decoded, original_length)
    except Exception as error:
        log.debug("torchaudio codec path unavailable: %s", error)

    try:
        decoded = _codec_via_soundfile(samples, sample_rate, bitrate_kbps)
        log.info("Codec simulation via soundfile OGG/Vorbis round trip "
                 "(~%d kbps)", bitrate_kbps)
        return match_length(decoded, original_length)
    except Exception as error:
        log.debug("soundfile codec path unavailable: %s", error)

    log.warning("No codec backend available; using DSP narrowband emulation "
                "(band limit + mu-law quantization)")
    return match_length(_codec_dsp_emulation(samples, sample_rate,
                                             bitrate_kbps),
                        original_length)


def _codec_quality(bitrate_kbps: int, low: int = 6, high: int = 64) -> float:
    """Map a communications bitrate onto a 0..1 quality scale."""
    return float(np.clip((bitrate_kbps - low) / (high - low), 0.0, 1.0))


def _codec_via_torchaudio(samples: np.ndarray, sample_rate: int,
                          bitrate_kbps: int) -> np.ndarray:
    import torch
    import torchaudio
    from torchaudio.io import AudioEffector, CodecConfig

    last_error: Optional[Exception] = None
    for encoder, codec_rate in (("libopus", 48000), ("vorbis", sample_rate)):
        try:
            waveform = torch.from_numpy(samples).unsqueeze(0)
            if sample_rate != codec_rate:
                waveform = torchaudio.functional.resample(
                    waveform, sample_rate, codec_rate)
            effector = AudioEffector(
                format="ogg", encoder=encoder,
                codec_config=CodecConfig(bit_rate=bitrate_kbps * 1000))
            encoded = effector.apply(waveform.T.contiguous(), codec_rate)
            decoded = encoded.T
            if sample_rate != codec_rate:
                decoded = torchaudio.functional.resample(
                    decoded, codec_rate, sample_rate)
            return decoded.squeeze(0).numpy().astype(np.float32)
        except Exception as error:
            last_error = error
    raise RuntimeError("AudioEffector failed for all encoders") from last_error


def _codec_via_soundfile(samples: np.ndarray, sample_rate: int,
                         bitrate_kbps: int) -> np.ndarray:
    buffer = io.BytesIO()
    # libsndfile compression level: 0.0 = highest quality, 1.0 = smallest
    sf.write(buffer, samples, sample_rate, format="OGG", subtype="VORBIS",
             compression_level=1.0 - _codec_quality(bitrate_kbps))
    buffer.seek(0)
    decoded, _ = sf.read(buffer, dtype="float32")
    if decoded.ndim > 1:
        decoded = decoded.mean(axis=1)
    return decoded


def _codec_dsp_emulation(samples: np.ndarray, sample_rate: int,
                         bitrate_kbps: int) -> np.ndarray:
    quality = _codec_quality(bitrate_kbps)
    codec_rate = min(int(4000 + quality * 12000), sample_rate)
    quantization_bits = int(round(6 + quality * 6))
    narrowband = scipy.signal.resample_poly(samples, codec_rate, sample_rate)
    mu = float(2 ** quantization_bits - 1)
    companded = np.sign(narrowband) * np.log1p(mu * np.abs(narrowband)) / np.log1p(mu)
    quantized = np.round(companded * mu) / mu
    expanded = np.sign(quantized) * ((1.0 + mu) ** np.abs(quantized) - 1.0) / mu
    restored = scipy.signal.resample_poly(expanded, sample_rate, codec_rate)
    return restored.astype(np.float32)


# ---------------------------------------------------------------------------
# Stages: Configuration C
# ---------------------------------------------------------------------------

def add_room_tone(samples: np.ndarray, sample_rate: int,
                  level_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix in a constant low-amplitude static background room tone."""
    tone = generate_room_tone(len(samples), sample_rate, rng)
    amplitude = 10.0 ** (level_db / 20.0)
    log.info("Room tone at %.1f dBFS", level_db)
    return (samples + amplitude * tone).astype(np.float32)


def add_pink_noise_to_speech(samples: np.ndarray, sample_rate: int,
                             snr_db: float, silence_threshold_db: float,
                             rng: np.random.Generator,
                             frame_ms: float = 30.0) -> np.ndarray:
    """Layer pink noise over the non-silent segments at a target SNR."""
    active = active_sample_mask(samples, sample_rate, frame_ms,
                                silence_threshold_db)
    if not active.any():
        log.warning("No non-silent segments detected; skipping pink noise")
        return samples

    pink = generate_pink_noise(len(samples), rng)
    signal_power = float(np.mean(samples[active] ** 2))
    noise_power = float(np.mean(pink[active] ** 2))
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    pink *= np.sqrt(target_noise_power / (noise_power + EPS))

    # Feather the on/off boundaries (~10 ms) so the noise bed does not
    # switch audibly at segment edges.
    fade_length = max(int(sample_rate * 0.010), 1)
    window = np.hanning(2 * fade_length + 1)
    envelope = scipy.signal.convolve(active.astype(np.float64),
                                     window / window.sum(), mode="same")
    log.info("Pink noise on %.1f%% of samples at %.1f dB SNR",
             100.0 * active.mean(), snr_db)
    return (samples + pink * envelope).astype(np.float32)


def apply_packet_loss(samples: np.ndarray, sample_rate: int,
                      frame_ms: float, drop_probability: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Zero out random ultra-short micro-frames to simulate packet loss."""
    frame_length = max(int(sample_rate * frame_ms / 1000.0), 1)
    num_frames = int(np.ceil(len(samples) / frame_length))
    dropped = rng.random(num_frames) < drop_probability
    keep_mask = np.repeat(~dropped, frame_length)[:len(samples)]
    log.info("Packet loss: dropped %d/%d frames of %.1f ms (p=%.2f)",
             int(dropped.sum()), num_frames, frame_ms, drop_probability)
    return (samples * keep_mask).astype(np.float32)


# ---------------------------------------------------------------------------
# Chain assembly and execution
# ---------------------------------------------------------------------------

def build_chain(mode: str, args: argparse.Namespace,
                rng: np.random.Generator) -> List[Tuple[str, Stage]]:
    """Return the named list of stages for the requested configuration."""
    chains: Dict[str, List[Tuple[str, Stage]]] = {
        "A": [
            ("room impulse response",
             partial(apply_room_impulse_response, ir_dir=Path(args.ir_dir),
                     rng=rng, wet_mix=args.ir_wet_mix)),
            (f"mp3 compression {args.mp3_bitrate} kbps",
             partial(apply_mp3_compression, bitrate_kbps=args.mp3_bitrate)),
            ("spectral gate",
             partial(apply_spectral_gate, threshold_db=args.gate_threshold_db,
                     attenuation_db=args.gate_attenuation_db)),
        ],
        "B": [
            ("synthetic reverb",
             partial(apply_synthetic_reverb, rt60_seconds=args.rt60,
                     wet_mix=args.wet_mix, rng=rng)),
            ("codec simulation",
             partial(apply_codec_simulation, bitrate_kbps=args.codec_bitrate)),
        ],
        "C": [
            ("static room tone",
             partial(add_room_tone, level_db=args.room_tone_db, rng=rng)),
            ("pink noise on speech",
             partial(add_pink_noise_to_speech, snr_db=args.pink_snr_db,
                     silence_threshold_db=args.silence_threshold_db, rng=rng)),
            ("packet loss",
             partial(apply_packet_loss, frame_ms=args.packet_frame_ms,
                     drop_probability=args.packet_drop_prob, rng=rng)),
        ],
    }
    return chains[mode]


def run_chain(samples: np.ndarray, sample_rate: int,
              chain: List[Tuple[str, Stage]]) -> np.ndarray:
    for index, (name, stage) in enumerate(chain, start=1):
        log.info("Stage %d/%d: %s", index, len(chain), name)
        samples = stage(samples, sample_rate)
        samples = np.clip(samples, -1.0, 1.0)
    return samples


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-stage speech augmentation (modes A, B, C)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", required=True, type=Path,
                        help="Path to the input .wav file")
    parser.add_argument("--output", required=True, type=Path,
                        help="Path for the augmented .wav output")
    parser.add_argument("--mode", required=True, choices=["A", "B", "C"],
                        help="Transformation chain to apply")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible augmentation")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging")

    group_a = parser.add_argument_group("mode A options")
    group_a.add_argument("--ir-dir", default="impulse_responses",
                         help="Directory of impulse-response audio files")
    group_a.add_argument("--ir-wet-mix", type=float, default=1.0,
                         help="Room simulation wet/dry mix (0..1)")
    group_a.add_argument("--mp3-bitrate", type=int, default=128, choices=MP3_BITRATES,
                         help="MP3 bitrate in kbps")
    group_a.add_argument("--gate-threshold-db", type=float, default=-45.0,
                         help="Spectral gate threshold (dB below peak)")
    group_a.add_argument("--gate-attenuation-db", type=float, default=-30.0,
                         help="Gain applied to bins below the gate threshold (dB)")

    group_b = parser.add_argument_group("mode B options")
    group_b.add_argument("--rt60", type=float, default=0.6,
                         help="Reverb decay time in seconds")
    group_b.add_argument("--wet-mix", type=float, default=0.35,
                         help="Reverb wet/dry mix (0..1)")
    group_b.add_argument("--codec-bitrate", type=int, default=24,
                         help="Codec bitrate in kbps")

    group_c = parser.add_argument_group("mode C options")
    group_c.add_argument("--room-tone-db", type=float, default=-50.0,
                         help="Room-tone level in dBFS")
    group_c.add_argument("--pink-snr-db", type=float, default=25.0,
                         help="SNR of pink noise vs. speech in dB")
    group_c.add_argument("--silence-threshold-db", type=float, default=-40.0,
                         help="Frame RMS threshold separating speech from silence")
    group_c.add_argument("--packet-frame-ms", type=float, default=5.0,
                         help="Micro-frame duration for packet loss in ms")
    group_c.add_argument("--packet-drop-prob", type=float, default=0.08,
                         help="Probability of dropping each micro-frame")

    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    if any(isinstance(v, float) and not np.isfinite(v) for v in vars(args).values()):
        parser.error("parameters must be finite")
    if not 0 <= args.packet_drop_prob <= 1:
        parser.error("--packet-drop-prob must be between 0 and 1")
    if not 0 <= args.ir_wet_mix <= 1 or not 0 <= args.wet_mix <= 1:
        parser.error("wet mixes must be between 0 and 1")
    if min(args.rt60, args.packet_frame_ms, args.codec_bitrate) <= 0:
        parser.error("decay, frame length and codec bitrate must be positive")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s")

    if not args.input.is_file():
        log.error("Input file not found: %s", args.input)
        return 1

    seed = resolve_seed(args.seed)
    log.info("Seed: %d (repeat with --seed %d in the same environment)",
             seed, seed)
    try:
        if args.output.exists() and args.input.samefile(args.output):
            raise ValueError("Use a different output path to preserve the input.")
        rng = make_rng(seed)
        samples, sample_rate = load_audio_mono(args.input)
        log.info("Loaded %s: %.2f s at %d Hz",
                 args.input, len(samples) / sample_rate, sample_rate)

        chain = build_chain(args.mode, args, rng)
        augmented = run_chain(samples, sample_rate, chain)

        save_audio(args.output, augmented, sample_rate)
    except (OSError, ValueError, RuntimeError) as error:
        log.error("%s", error, exc_info=args.verbose)
        return 1
    log.info("Wrote %s (mode %s)", args.output, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
