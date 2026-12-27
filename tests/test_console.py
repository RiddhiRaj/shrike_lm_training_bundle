import contextlib
import io
import json
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer

import shrike
from shrike_tasks import console


class SerialPort:
    def __init__(self, *chunks):
        self.chunks = iter(chunks)
        self.requests = []

    def write(self, data):
        self.requests.append(data)

    def readline(self, size):
        return next(self.chunks)


class ConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = console.ROOT / "models/butterfly-tinystories-12m"
        cls.tokenizer = Tokenizer.from_file(str(folder / "data/tokenizer.json"))

    def test_cli(self):
        args = shrike.build_parser().parse_args(["console", "--prompt", "A cat"])
        self.assertFalse(args.flash)
        self.assertEqual(args.model, "tinystories")
        self.assertEqual(args.max_new_tokens, 24)

    def test_usb_generation(self):
        port = SerialPort(
            b"Starting up\r\n", b"SHRIKE_READY 1 dc", b"21c1d6\n",
            b"SHRIKE_PREFILL 8 9\n", b"SHRIKE_TOKEN 286\n", b"SHRIKE_TOKEN 1284\n",
            b'SHRIKE_DONE {"generated_tokens":2,"prompt_tokens":9,"decode_steps":1}\n',
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            console.handshake(port, "dc21c1d6")
            stats = console.generate(port, self.tokenizer, "Once upon a time, a little robot", 2)
        self.assertEqual(port.requests, [b"?\n", b"s 2 1 433 442 262 401 15 262 394 2065\n"])
        self.assertEqual(output.getvalue(), " was walking\n")
        self.assertEqual(stats["decode_steps"], 1)

    def test_context_limits(self):
        port = SerialPort(b'SHRIKE_DONE {"generated_tokens":0,"prompt_tokens":127}\n')
        with contextlib.redirect_stdout(io.StringIO()):
            console.generate(port, self.tokenizer, " a" * 126, 24)
        self.assertTrue(port.requests[0].startswith(b"s 1 1 "))
        for prompt in [" ", " a" * 127]:
            with self.assertRaises(ValueError):
                console.generate(port, self.tokenizer, prompt, 24)
        self.assertEqual(len(port.requests), 1)

    def test_report_accepts_old_and_new_firmware(self):
        stats = {"prefill_us": 123000, "decode_steps": 1, "generated_tokens": 2, "decode_tps": 7.5}
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            console.report(stats)
            console.report(dict(stats, reused_tokens=4))
        old, new = output.getvalue().splitlines()
        self.assertNotIn("reused", old)
        self.assertIn("4 prompt tokens reused", new)
        self.assertIn("7.50 tokens/s", new)

    def test_bad_responses(self):
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            console.handshake(SerialPort(b"SHRIKE_READY 1 12345678\n"), "dc21c1d6")
        with self.assertRaisesRegex(RuntimeError, "Invalid prompt"):
            console.generate(SerialPort(b"SHRIKE_ERROR Invalid prompt\n"), self.tokenizer, "hello", 3)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            console.generate(SerialPort(b'SHRIKE_DONE {"generated_tokens":1}\n'), self.tokenizer, "x", 1)
        with self.assertRaises(TimeoutError):
            next(console.records(SerialPort(), -1))

    def test_flash_inputs_and_partitions(self):
        for name in ("tinystories", "simplewiki"):
            folder = console.ROOT / "models" / f"butterfly-{name}-12m" / "deployment"
            crc = json.loads((folder / "model.manifest.json").read_text())["payload_crc32"]
            with patch.object(console.subprocess, "run") as run:
                console.flash("COM5", folder / "model.bin", crc)
                self.assertEqual(run.call_count, 2)
                command = run.call_args.args[0]
                self.assertEqual(command[-8::2], ["0x0", "0x8000", "0x10000", "0x180000"])
                self.assertIn("COM5", command)
                self.assertNotIn("--erase-all", command)
            with patch.object(console.subprocess, "run") as run:
                with self.assertRaises(ValueError):
                    console.flash("COM5", folder / "model.bin", "00000000")
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
