# Mode B · Codec simulation

[Back to the suite](README.md)

Mode B adds room reflections before passing a mono signal through a lossy codec. This order models a microphone capturing a reverberant room before the call software encodes the audio. The final file is WAV so that saving it adds no further lossy compression.

## Controls

| CLI flag | Default | UI range | Effect |
| --- | --- | --- | --- |
| `--rt60` | 0.6 s | 0.1–2.5 s | Time for the synthetic impulse response envelope to fall by 60 dB |
| `--wet-mix` | 0.35 | 0–1 | Fraction of the signal supplied by the reverberated copy |
| `--codec-bitrate` | 24 | 6–64 kbps | Target bitrate or quality setting, depending on the backend |

For a codec-only comparison, set `--wet-mix 0`. Use the same input and seed at both settings.

```sh
python augment_speech.py --input demo.wav --output outputs/low.wav --mode B --seed 42 --wet-mix 0 --codec-bitrate 8
python augment_speech.py --input demo.wav --output outputs/high.wav --mode B --seed 42 --wet-mix 0 --codec-bitrate 48
```

Compare sharp onsets and the ends of vowels. The final WAV sizes should match because the files contain the same number of uncompressed samples.

## Signal path

1. **Room response.** Generate seeded Gaussian noise for `1.5 × RT60` seconds at the input sample rate. Multiply it by `exp(-6.908 × t / RT60)`, where `t` is measured in seconds, then normalize the peak.
2. **Convolution.** Convolve with the input and trim to the original sample count. Match the wet peak to the dry peak and mix using `(1 − wet_mix) × dry + wet_mix × wet`.
3. **Codec.** Encode and decode in memory using the first available backend below. Trim or zero-pad to the source length. The chain clips each stage to the interval from −1 to 1.

### Backend selection

| Path | How the bitrate control works |
| --- | --- |
| Optional TorchAudio `AudioEffector` | Requests the bitrate from the encoder. Tries Opus at 48 kHz first, then Vorbis. Resamples back to the source rate when needed. |
| SoundFile / Ogg Vorbis | Maps 6–64 kbps onto a quality scale. The requested value is an approximation, and the encoded bitrate varies with the signal. |
| DSP fallback | Reduces the sample rate and applies μ-law quantization. No compressed bitstream is produced. |

Check the terminal log for the active path. The default installation omits Torch and TorchAudio. Existing installations with a compatible AudioEffector and FFmpeg can use that path automatically. Use `--verbose` to see why a backend was skipped.

## Comparing implementations

If you port this chain, compare the room decay, spectral changes, clipping and output timing separately. Check decoded sample counts after resampling. For an additional MP3 export, account for encoder delay and padding when measuring duration. A matching duration alone does not guarantee sample alignment.

See [the Python stages](augment_speech.py) and [the end-to-end checks](tests/test_audio.py).
