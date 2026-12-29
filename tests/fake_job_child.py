"""Small stdlib-only child used by tests/test_job_process.py."""
from __future__ import annotations

import json
import os
import sys
import time


def main() -> int:
    fd = int(sys.argv[1])
    stream = os.fdopen(fd, "w", encoding="utf-8", buffering=1)

    def send(payload: dict) -> None:
        try:
            stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
            stream.flush()
        except (BrokenPipeError, OSError):
            pass

    first = sys.stdin.buffer.readline()
    if not first:
        return 2
    start = json.loads(first.decode("utf-8"))
    parameters = start["parameters"]
    config = start["config"]
    required = {
        "input_dir", "output_dir", "state_dir", "weights_path",
        "grain_dir", "cache_dir",
    }
    if not required.issubset(config):
        send({"type": "error", "message": "config payload missing fields"})
        return 1
    expected_input = parameters.get("expect_input_dir")
    if expected_input is not None and config.get("input_dir") != expected_input:
        send({"type": "error", "message": "input_dir config mismatch"})
        return 1

    mode = parameters.get("test_mode", "complete")
    send({"type": "progress", "percent": 25, "eta_seconds": 40})

    if mode == "error":
        send({"type": "error", "message": "stub failure"})
        return 1
    if mode == "crash":
        return 7
    if mode == "hang":
        time.sleep(60)
        return 0
    if mode == "allocate":
        blob = bytearray(128 * 1024 * 1024)
        for offset in range(0, len(blob), 4096):
            blob[offset] = 1
        send({"type": "progress", "percent": 50, "eta_seconds": 20})
        time.sleep(0.2)
        send({"type": "outcome", "outcome": "completed"})
        return 0
    if mode == "wait_control":
        for line in sys.stdin.buffer:
            try:
                message = json.loads(line.decode("utf-8"))
            except Exception:
                continue
            if (
                isinstance(message, dict)
                and message.get("type") == "control"
                and message.get("action") in (
                    "pause", "suspend", "cancel", "shutdown"
                )
            ):
                send({"type": "progress", "percent": 60, "eta_seconds": None})
                send({"type": "outcome", "outcome": "stopped"})
                return 0
        return 9

    send({"type": "progress", "percent": 50, "eta_seconds": 20})
    send({"type": "outcome", "outcome": "completed"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
