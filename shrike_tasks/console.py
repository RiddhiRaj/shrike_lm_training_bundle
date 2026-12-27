"""Interactive USB console for the on-device Butterfly runtime."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import serial
from serial.tools import list_ports
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


ROOT = Path(__file__).resolve().parents[1]
CONTEXT = 128
BAUD = 115200


def find_device() -> str:
    ports = [p.device for p in list_ports.comports() if (p.vid, p.pid) == (0x303A, 0x1001)]
    if len(ports) != 1:
        raise RuntimeError("Connect one Shrike-Fi over USB or select its serial port with --device.")
    return ports[0]


def validate_model(path: Path, expected_crc: str) -> None:
    data = path.read_bytes()
    if not 128 < len(data) <= 0x680000:
        raise ValueError(f"Invalid model size in {path}")
    magic, version, offset, size, crc = struct.unpack_from("<8s4I", data)
    if (magic, version, offset, size) != (b"SHRKLM1\0", 1, 128, len(data)):
        raise ValueError(f"Invalid model header in {path}")
    if crc != int(expected_crc, 16) or zlib.crc32(data[offset:]) != crc:
        raise ValueError(f"Model CRC does not match its manifest in {path}")


def flash(device: str, model: Path, expected_crc: str) -> None:
    """Build the board application and write its images and the selected model."""
    validate_model(model, expected_crc)
    firmware = ROOT / "firmware"
    build = firmware / ".pio" / "build" / "shrike-fi"
    subprocess.run([sys.executable, "-m", "platformio", "run", "-d", str(firmware)], check=True)
    subprocess.run([
        sys.executable, "-m", "esptool", "--chip", "esp32s3", "--port", device,
        "--baud", "460800", "write-flash", "--flash-size", "8MB",
        "0x0", str(build / "bootloader.bin"),
        "0x8000", str(build / "partitions.bin"),
        "0x10000", str(build / "firmware.bin"),
        "0x180000", str(model),
    ], check=True)


def open_port(device: str, flashed: bool) -> serial.Serial:
    # Avoid toggling the USB reset lines when reopening the board.
    port = serial.Serial(port=None, baudrate=BAUD, timeout=0.25, write_timeout=3)
    port.dtr = port.rts = False
    port.port = device
    if flashed:
        time.sleep(1)
    deadline = time.monotonic() + (12 if flashed else 0)
    while True:
        try:
            port.open()
            return port
        except serial.SerialException:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)


def records(port, timeout: float, *, probe: bool = False):
    """Handle short serial reads and discard unrelated boot/diagnostic lines."""
    deadline = time.monotonic() + timeout
    next_probe = 0.0
    pending = bytearray()
    while time.monotonic() < deadline:
        if probe and time.monotonic() >= next_probe:
            port.write(b"?\n")
            next_probe = time.monotonic() + 2
        pending.extend(port.readline(4096))
        if len(pending) > 4096:
            raise RuntimeError("Unexpected serial data. Check the port and firmware.")
        if not pending.endswith(b"\n"):
            continue
        line = pending.decode("utf-8", errors="replace").strip()
        pending.clear()
        if line.startswith(("FATAL:", "ERROR:", "SHRIKE_ERROR ")):
            raise RuntimeError(line)
        if probe and line.startswith(("Commands:", "MOTE_READY")):
            raise RuntimeError("Install the ShrikeLM USB firmware using console --flash --device PORT.")
        if line.startswith("SHRIKE_"):
            tag, _, data = line.partition(" ")
            yield tag, data
    raise TimeoutError("No complete response from ShrikeLM. Check the port, firmware and model.")


def handshake(port, expected_crc: str) -> None:
    for tag, data in records(port, 60, probe=True):
        if tag != "SHRIKE_READY":
            continue
        if data != f"1 {expected_crc}":
            raise RuntimeError("Firmware or model mismatch. Check --model or flash the matching release.")
        return


def generate(port, tokenizer: Tokenizer, prompt: str, limit: int, *, interactive: bool = False) -> dict:
    if not prompt.strip():
        raise ValueError("Enter a non-empty prompt.")
    ids = [tokenizer.token_to_id("<bos>"), *tokenizer.encode(prompt, add_special_tokens=False).ids]
    if len(ids) >= CONTEXT:
        raise ValueError(f"Prompt uses {len(ids)} tokens including BOS. Shorten it to 127 or fewer.")
    limit = min(limit, CONTEXT - len(ids))
    if limit < 1:
        raise ValueError("Request at least one new token.")
    command = f"s {limit} " + " ".join(map(str, ids)) + "\n"
    port.write(command.encode("ascii"))
    decoder = DecodeStream(skip_special_tokens=True)
    received = 0
    if interactive:
        print("Shrike ›", end="", flush=True)
    for tag, data in records(port, 300):
        if interactive and not received and tag in ("SHRIKE_TOKEN", "SHRIKE_DONE") and sys.stdout.isatty():
            print("\r" + " " * 40 + "\rShrike ›", end="", flush=True)
        if tag == "SHRIKE_TOKEN":
            token = int(data)
            if not 0 <= token < tokenizer.get_vocab_size() or received >= limit:
                raise RuntimeError("Invalid token stream from the board.")
            received += 1
            piece = decoder.step(tokenizer, token)
            if piece:
                print(piece, end="", flush=True)
        elif tag == "SHRIKE_DONE":
            stats = json.loads(data)
            if stats["generated_tokens"] != received or stats["prompt_tokens"] != len(ids):
                raise RuntimeError("Incomplete serial transfer. Reconnect and retry.")
            print(flush=True)
            return stats
        elif tag == "SHRIKE_PREFILL":
            done, total = map(int, data.split())
            if interactive and sys.stdout.isatty():
                print(f"\rShrike › reading prompt {done}/{total}…", end="", flush=True)


def report(stats: dict) -> None:
    prefill = stats["prefill_us"] / 1_000_000
    rate = f" · {stats['decode_tps']:.2f} tokens/s" if stats["decode_steps"] else ""
    reused = stats.get("reused_tokens", 0)
    cache = f" ({reused} prompt tokens reused)" if reused else ""
    print(f"{stats['generated_tokens']} new tokens · prompt took {prefill:.2f}s{cache}{rate}", file=sys.stderr)


def run_console(args: argparse.Namespace) -> None:
    if not 1 <= args.max_new_tokens < CONTEXT:
        raise ValueError("--max-new-tokens must be between 1 and 127.")
    if args.flash and not args.device:
        raise ValueError("Specify the board to program with --device.")
    device = args.device or find_device()
    folder = ROOT / "models" / f"butterfly-{args.model}-12m"
    manifest = json.loads((folder / "deployment" / "model.manifest.json").read_text(encoding="utf-8"))
    crc = manifest["payload_crc32"]
    tokenizer = Tokenizer.from_file(str(folder / "data" / "tokenizer.json"))
    if args.flash:
        flash(device, folder / "deployment" / "model.bin", crc)
    print(f"Connecting to Shrike-Fi on {device}…", file=sys.stderr)
    with open_port(device, args.flash) as port:
        handshake(port, crc)
        if args.prompt is not None:
            report(generate(port, tokenizer, args.prompt, args.max_new_tokens))
            return
        print(f"Butterfly · {args.model} · Enter a prompt, /bench or /quit.")
        while True:
            prompt = input("\nPrompt › ")
            if prompt.strip() == "/quit":
                return
            if prompt.strip() == "/bench":
                port.write(b"b\n")
                for tag, data in records(port, 120):
                    if tag == "SHRIKE_BENCHMARK":
                        print(json.dumps(json.loads(data), indent=2))
                        break
                continue
            if not prompt.strip():
                continue
            try:
                report(generate(port, tokenizer, prompt, args.max_new_tokens, interactive=True))
            except ValueError as exc:
                print(f" {exc}", file=sys.stderr)
