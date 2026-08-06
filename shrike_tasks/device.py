from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any


RESULT_PATTERN = re.compile(r"SHRIKE_BENCHMARK\s+(\{.*\})")


def benchmark_serial(device: str, baud: int, timeout: float, output: str | Path | None) -> dict[str, Any]:
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("Install pyserial to benchmark a physical board") from exc

    deadline = time.monotonic() + timeout
    lines: list[str] = []
    result: dict[str, Any] | None = None
    with serial.Serial(device, baudrate=baud, timeout=1) as port:
        port.write(b"b\n")
        while time.monotonic() < deadline:
            raw = port.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").rstrip()
            lines.append(line)
            match = RESULT_PATTERN.search(line)
            if match:
                result = json.loads(match.group(1))
                break
    if result is None:
        tail = "\n".join(lines[-20:])
        raise TimeoutError(f"No SHRIKE_BENCHMARK result from {device}. Last output:\n{tail}")
    if output:
        Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
