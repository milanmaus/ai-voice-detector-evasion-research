"""Generate a small, voice-like example with no recordings or network access."""

import io
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf


def demo_wav() -> bytes:
    """A sequence of synthetic vowels, with pauses to reveal noise and decay."""
    rate = 24000
    rng = np.random.default_rng(42)
    audio = np.zeros(4 * rate)
    # Start, duration, pitch, amplitude and three formant frequencies per vowel.
    vowels = [
        (0.12, .32, 132, .78, (720, 1220, 2600)),
        (0.46, .22, 148, .48, (400, 1930, 2550)),
        (0.73, .49, 144, .97, (520,  890, 2440)),
        (1.45, .18, 123, .55, (420, 1790, 2490)),
        (1.63, .37, 152, .86, (690, 1260, 2700)),
        (2.05, .25, 129, .59, (330,  870, 2210)),
        (2.65, .28, 138, .72, (440, 1940, 2450)),
        (2.98, .21, 148, .52, (520,  920, 2520)),
        (3.22, .55, 121, .90, (750, 1180, 2560)),
    ]
    for start, duration, pitch, level, formants in vowels:
        t = np.arange(round(duration * rate)) / rate
        phase = np.cumsum(pitch * (1.08 - .17 * t / duration)) / rate
        voice = signal.sawtooth(2 * np.pi * phase, width=.88)
        voice += .04 * rng.standard_normal(len(t))
        sound = sum(signal.lfilter(*signal.iirpeak(f, f / 105, fs=rate), voice)
                    for f in formants)
        envelope = np.sin(np.pi * (t / duration) ** .68) ** .85
        sound *= envelope * (.87 + .13 * np.sin(2 * np.pi * 6 * t))
        index = round(start * rate)
        audio[index:index + len(t)] += level * sound / max(abs(sound))
    buf = io.BytesIO()
    sf.write(buf, .78 * audio, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


if __name__ == "__main__":
    path = Path("demo.wav")
    with path.open("xb") as output:
        output.write(demo_wav())
    print(f"Created {path} (synthetic vowels, 4 s, 24 kHz)")
