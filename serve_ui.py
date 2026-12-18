#!/usr/bin/env python3
"""Local comparison UI for the speech augmentation framework.

Serves a single page where you upload an audio file, pick a mode
(A, B, or C), tune the intensity of every stage with sliders, and
listen to / download the augmented result. Uses only the Python
standard library on top of augment_speech.py.

Usage:
    python serve_ui.py [--host 127.0.0.1] [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

import augment_speech as aug
from demo import demo_wav

WEB = Path(__file__).with_name("web")
# Third-party transforms seed the process-wide random generator.
PROCESSING = Lock()

log = logging.getLogger("serve_ui")

@dataclass
class Param:
    """One tunable stage parameter: rendered as a slider, validated on POST."""
    key: str            # query-string name; matches the CLI flag's dest
    flag: str           # augment_speech.py CLI flag
    label: str
    minimum: float
    maximum: float
    step: float
    default: float
    unit: str = ""
    choices: Optional[List[int]] = None  # discrete allowed values (e.g. MP3)

    def clean(self, raw: str) -> float:
        value = float(raw)  # ValueError -> handled as HTTP 400 by caller
        if not np.isfinite(value):
            raise ValueError(f"{self.key} must be finite")
        if self.choices:
            return min(self.choices, key=lambda c: abs(c - value))
        return float(np.clip(value, self.minimum, self.maximum))

    def is_integer(self) -> bool:
        return self.choices is not None or (
            float(self.step).is_integer() and float(self.default).is_integer())


PARAM_SPECS: Dict[str, List[Param]] = {
    "A": [
        Param("ir_wet_mix", "--ir-wet-mix",
              "Room mix", 0.0, 1.0, 0.05, 1.0),
        Param("mp3_bitrate", "--mp3-bitrate",
              "MP3 bitrate", 8, 320, 1, 128, " kbps",
              choices=aug.MP3_BITRATES),
        Param("gate_threshold_db", "--gate-threshold-db",
              "Gate threshold",
              -80, -20, 1, -45, " dB"),
        Param("gate_attenuation_db", "--gate-attenuation-db",
              "Gate attenuation", -60, 0, 1, -30, " dB"),
    ],
    "B": [
        Param("rt60", "--rt60",
              "Decay time (RT60)", 0.1, 2.5, 0.05, 0.6, " s"),
        Param("wet_mix", "--wet-mix",
              "Reverb mix", 0.0, 1.0, 0.05, 0.35),
        Param("codec_bitrate", "--codec-bitrate",
              "Codec bitrate", 6, 64, 2, 24, " kbps"),
    ],
    "C": [
        Param("room_tone_db", "--room-tone-db",
              "Room tone level", -70.0, -30.0, 1, -50.0, " dBFS"),
        Param("pink_snr_db", "--pink-snr-db",
              "Pink noise SNR", 5, 40, 1, 25, " dB"),
        Param("silence_threshold_db", "--silence-threshold-db",
              "Speech threshold", -60, -20, 1, -40, " dB"),
        Param("packet_frame_ms", "--packet-frame-ms",
              "Frame length", 1.0, 20.0, 0.5, 5.0, " ms"),
        Param("packet_drop_prob", "--packet-drop-prob",
              "Drop probability", 0.0, 0.5, 0.01, 0.08),
    ],
}


def render_index() -> str:
    """Expose the same parameter definitions to the controls and the server."""
    config = {mode: [asdict(param) for param in params]
              for mode, params in PARAM_SPECS.items()}
    page = (WEB / "index.html").read_text(encoding="utf-8")
    return page.replace("{{PARAMS}}", json.dumps(config))


# ---------------------------------------------------------------------------
# Request handling
# ---------------------------------------------------------------------------

def build_cli_args(mode: str, query: Dict[str, List[str]],
                   input_path: Path, output_path: Path) -> List[str]:
    """Translate validated query parameters into an augment_speech argv."""
    argv = ["--input", str(input_path), "--output", str(output_path),
            "--mode", mode]
    for param in PARAM_SPECS[mode]:
        if param.key not in query:
            continue
        value = param.clean(query[param.key][0])
        formatted = str(int(value)) if param.is_integer() else f"{value:g}"
        argv += [param.flag, formatted]
    return argv


def augment_bytes(audio_bytes: bytes, suffix: str, mode: str,
                  query: Dict[str, List[str]]) -> tuple[bytes, int]:
    """Run one augmentation chain over raw uploaded audio.

    Returns the augmented wav bytes and the seed that was used, so the
    same settings can be used again."""
    requested = query.get("seed", [None])[0]
    if requested and not requested.isdecimal():
        raise ValueError("Seed must be a non-negative integer.")
    seed = aug.resolve_seed(int(requested) if requested else None)

    with tempfile.TemporaryDirectory(prefix="augment_ui_") as tmp:
        input_path = Path(tmp) / f"input{suffix}"
        output_path = Path(tmp) / "output.wav"
        input_path.write_bytes(audio_bytes)

        argv = build_cli_args(mode, query, input_path, output_path)
        argv += ["--seed", str(seed)]
        log.info("Running chain: mode %s, args %s", mode, argv[6:])
        args = aug.parse_args(argv)
        samples, sample_rate = aug.load_audio_mono(input_path)
        with PROCESSING:
            rng = aug.make_rng(seed)
            chain = aug.build_chain(mode, args, rng)
            augmented = aug.run_chain(samples, sample_rate, chain)
        aug.save_audio(output_path, augmented, sample_rate)
        return output_path.read_bytes(), seed


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._reply(200, render_index().encode(), "text/html; charset=utf-8")
        elif path == "/demo.wav":
            self._reply(200, demo_wav(), "audio/wav")
        elif path == "/style.css":
            self._reply(200, (WEB / "style.css").read_bytes(), "text/css")
        elif path == "/app.js":
            self._reply(200, (WEB / "app.js").read_bytes(), "text/javascript")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/augment":
            self.send_error(404)
            return
        query = parse_qs(parsed.query)
        mode = query.get("mode", [""])[0].upper()
        if mode not in PARAM_SPECS:
            self._reply(400, b"mode must be A, B, or C", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._reply(400, b"Invalid upload length.", "text/plain")
            return
        if length <= 0:
            self._reply(400, b"empty upload", "text/plain")
            return
        filename = self.headers.get("X-Filename", "input.wav")
        suffix = Path(filename).suffix.lower()
        if suffix not in aug.IR_AUDIO_EXTENSIONS:
            suffix = ".wav"

        audio_bytes = self.rfile.read(length)
        try:
            wav_bytes, seed_used = augment_bytes(audio_bytes, suffix, mode,
                                                 query)
        except ValueError as error:
            self._reply(400, str(error).encode(), "text/plain")
            return
        except Exception:
            log.exception("Augmentation failed")
            self._reply(500, b"Processing failed. Check the server log for details.",
                        "text/plain")
            return
        self._reply(200, wav_bytes, "audio/wav",
                    extra_headers={"X-Seed-Used": str(seed_used)})

    def _reply(self, code: int, body: bytes, content_type: str,
               extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *fmt_args) -> None:
        log.info("%s " + fmt, self.address_string(), *fmt_args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Speech augmentation web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("Serving on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
