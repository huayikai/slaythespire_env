"""Process that CommunicationMod spawns (``command=`` in its config.properties).  Bridges the game's stdin/stdout to the
controller (``driver.py``) over a localhost TCP socket.

Game side (CommunicationMod 1.2.1): it writes one JSON message per line to our stdin (platform default
charset, i.e. the ANSI code page) and reads newline-terminated command lines from our stdout.  We must print ``ready``
once; CommunicationMod waits ``maxInitializationTimeout`` seconds for it while the game is still initialising.

Controller side: JSON lines.
  relay -> controller   {"t":"hello","token":..,"pid":..,"enc":..}
                        {"t":"game","n":<1-based count of game lines>,"line":<decoded line>}
                        {"t":"sent","seq":..,"n_before":<game lines received before the command was written>}
                        {"t":"eof"}                         (game closed our stdin)
  controller -> relay   {"t":"cmd","seq":..,"cmd":"play 1"}
                        {"t":"close"}

The relay adds no interpretation.  Its numbering lets the controller prove ordering: a reply belongs to a command iff
its ``n`` is greater than the ``n_before`` reported for that command.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import sys
import threading


def ansi_codec() -> str:
    """Java 8 on Windows decodes/encodes with the ANSI code page unless file.encoding is overridden."""
    try:
        return "cp%d" % ctypes.windll.kernel32.GetACP()
    except Exception:  # not Windows
        return "utf-8"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", required=True)
    args = ap.parse_args()
    enc = ansi_codec()

    sock = socket.create_connection(("127.0.0.1", args.port), timeout=30)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sf = sock.makefile("rwb", buffering=0)
    send_lock = threading.Lock()

    def send(obj) -> None:
        data = (json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
        with send_lock:
            sock.sendall(data)

    game_in = sys.stdin.buffer   # messages from the game
    game_out = sys.stdout.buffer  # commands to the game
    state = {"n": 0}

    send({"t": "hello", "token": args.token, "pid": os.getpid(), "enc": enc})
    game_out.write(b"ready\n")
    game_out.flush()

    def pump_commands() -> None:
        rfile = sock.makefile("rb")
        for raw in rfile:
            msg = json.loads(raw.decode("utf-8"))
            if msg["t"] == "cmd":
                n_before = state["n"]
                game_out.write(msg["cmd"].encode(enc) + b"\n")
                game_out.flush()
                send({"t": "sent", "seq": msg["seq"], "n_before": n_before})
            elif msg["t"] == "close":
                break
        os._exit(0)

    threading.Thread(target=pump_commands, daemon=True).start()

    for raw in game_in:  # blocks; ends when the game closes the pipe
        line = raw.rstrip(b"\r\n").decode(enc, errors="replace")
        if not line:
            continue
        state["n"] += 1
        send({"t": "game", "n": state["n"], "line": line})
    send({"t": "eof"})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # stderr goes to communication_mod_errors.log in the game dir
        print("relay failed: %r" % (e,), file=sys.stderr)
        raise
