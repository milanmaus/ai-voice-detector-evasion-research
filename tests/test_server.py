"""Exercise the same HTTP routes as the browser on an ephemeral loopback port."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
from pathlib import Path
import tempfile
from threading import Thread
import unittest

import soundfile as sf

import augment_speech as aug
import serve_ui as ui
from demo import demo_wav


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        cls.address = server.server_address
        Thread(target=server.serve_forever, daemon=True).start()

    def request(self, path, body=None):
        client = HTTPConnection(*self.address, timeout=15)
        try:
            client.request("GET" if body is None else "POST", path, body=body)
            response = client.getresponse()
            return response.status, response.headers, response.read()
        finally:
            client.close()

    def test_page_and_local_assets(self):
        for route in ["/", "/style.css", "/app.js", "/demo.wav"]:
            status, _, data = self.request(route)
            self.assertEqual(status, 200)
            self.assertTrue(data)
            self.assertNotIn(b"{{PARAMS}}", data)
        self.assertEqual(self.request("/demo.wav")[2], demo_wav())
        self.assertEqual(self.request("/serve_ui.py")[0], 404)

    def test_browser_matches_cli(self):
        original = demo_wav()
        status, headers, result = self.request(
            "/augment?mode=B&rt60=1.2&wet_mix=0.65&seed=42", original)
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Seed-Used"], "42")
        self.assertEqual(headers["Content-Type"], "audio/wav")
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
            src.write_bytes(original)
            self.assertEqual(aug.main(["--input", str(src), "--output", str(dst),
                                       "--mode", "B", "--rt60", "1.2",
                                       "--wet-mix", "0.65", "--seed", "42"]), 0)
            self.assertEqual(result, dst.read_bytes())

    def test_repeat_random_run_using_returned_seed(self):
        path = "/augment?mode=C&packet_drop_prob=0.15"
        status, headers, output = self.request(path, demo_wav())
        self.assertEqual(status, 200)
        self.assertEqual(sf.info(io.BytesIO(output)).frames, 96000)
        repeat = self.request(path + "&seed=" + headers["X-Seed-Used"], demo_wav())
        self.assertEqual(output, repeat[2])

    def test_defaults_match_cli(self):
        for mode, params in ui.PARAM_SPECS.items():
            args = aug.parse_args(["--input", "in.wav", "--output", "out.wav", "--mode", mode])
            for param in params:
                self.assertEqual(param.default, getattr(args, param.key))

    def test_bad_requests(self):
        for query, data in [("mode=Z", b"x"), ("mode=C", b""), ("mode=A", b"invalid"),
                            ("mode=B&rt60=nan", demo_wav()), ("mode=C&seed=0.4", demo_wav())]:
            with self.subTest(query=query):
                status, _, message = self.request("/augment?" + query, data)
                self.assertEqual(status, 400)
                self.assertNotIn(b"Traceback", message)
