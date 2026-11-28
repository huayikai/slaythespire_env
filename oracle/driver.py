"""Controller side of the truth adapter: ``TruthSession`` starts the pinned game, talks to it through ``relay.py`` and
enforces "exactly one state reply per command".

Reply accounting (CommunicationMod 1.2.1 sends one JSON message per accepted command once the game is stable again, one
``{"error":...}`` message for a rejected command, and one unsolicited menu state when the main menu is ready):

* every command gets a sequence number; the relay reports ``n_before`` (how many game messages it had received when the
  command was written) and numbers every game message ``n``;
* ``step()`` waits for exactly one game message with ``n > n_before``; no message within ``reply_timeout_s`` raises
  ``DroppedReply``; a second message before the next command is sent (checked right after the reply for ``settle_s`` and
  again at the start of the next ``step``) raises ``DuplicateReply``; a game message while no command is outstanding
  raises ``UnsolicitedMessage``; gaps or reordering in ``n`` raise ``ProtocolError``;
* ``close()`` re-checks that the total number of game messages equals 1 (menu) + number of commands.

Limit: the checks prove one reply per command, not that CommunicationMod chose the right moment to
send it; a state emitted before the game has finished all of its actions would show up as a snapshot difference.
"""
from __future__ import annotations

import json
import queue
import re
import secrets
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import launch


class ProtocolError(RuntimeError):
    pass


class DroppedReply(ProtocolError):
    pass


class DuplicateReply(ProtocolError):
    pass


class UnsolicitedMessage(ProtocolError):
    pass


class GameDied(ProtocolError):
    pass


class RecorderCheckFailed(ProtocolError):
    """The recorder's counters or truth conditions disagree with the driver (see TruthSession._check_recorder)."""


class TruthSession:
    def __init__(self, profile: str = "unlocked", run_dir: Optional[Path] = None, reply_timeout_s: float = 60.0,
                 settle_s: float = 0.05, startup_timeout_s: float = 300.0):
        self.profile = profile
        self.run_dir = Path(run_dir) if run_dir else None
        self.reply_timeout_s = reply_timeout_s
        self.settle_s = settle_s
        self.require_recorder = True  # unit tests with a fake relay turn this off
        self.startup_timeout_s = startup_timeout_s
        self.game: Optional[launch.GameProcess] = None
        self.verified: Dict[str, dict] = {}
        self.profile_sha256: Optional[str] = None
        self.relay_encoding: Optional[str] = None
        self.seq = 0
        self.commands_sent = 0
        self.game_messages = 0          # highest n seen
        self.menu_state: Optional[dict] = None
        self._events: "queue.Queue[dict]" = queue.Queue()
        self._listener: Optional[socket.socket] = None
        self._sock: Optional[socket.socket] = None
        self._token = secrets.token_hex(8)
        self._reader: Optional[threading.Thread] = None
        self._send_lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------------------------------------------------
    def launch(self) -> dict:
        """Verify target, restore profile, start game + relay, wait for the menu state.  Returns the menu state."""
        self.verified = launch.verify_target()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        port = self._listener.getsockname()[1]
        log_dir = self.run_dir or (launch.REPO / "runs" / "_logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir
        self.profile_sha256 = launch.profile_hash(self.profile)
        self.game = launch.launch_game(self.profile, ["--port", str(port), "--token", self._token],
                                       log_dir / "game.log", self.verified)
        try:
            self._accept_relay()
            first = self._next_game_event(self.startup_timeout_s, what="menu state")
            state = self._parse(first)
            if state.get("in_game") or "start" not in state.get("available_commands", []):
                raise ProtocolError(f"expected main-menu state first, got: {first['line'][:300]}")
            self.menu_state = state
            self._expect_quiet(self.settle_s, "after menu state")
            self._check_recorder(state, None)
            return state
        except BaseException:
            self.close()
            raise

    def start(self, seed: str, character: str = "IRONCLAD", ascension: int = 0) -> dict:
        """Launch (if needed) and send CommunicationMod's ``start`` command.  Returns the first in-game state."""
        if not re.fullmatch(r"[A-Za-z0-9]+", seed):
            raise ValueError("CommunicationMod seeds are [A-Za-z0-9]+")
        if self.game is None:
            self.launch()
        return self.step(f"start {character} {int(ascension)} {seed}")

    def close(self) -> int:
        """Stop relay, game and listener.  Idempotent.  Returns the game's exit code (-1 if it had to be killed)."""
        rc = 0
        try:
            if self._sock is not None:
                try:
                    self._send({"t": "close"})
                except OSError:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            if self._listener is not None:
                self._listener.close()
                self._listener = None
        finally:
            if self.game is not None:
                rc = self.game.stop()
        return rc

    def __enter__(self) -> "TruthSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- commands --------------------------------------------------------------------------------------------------
    def step(self, command: str) -> dict:
        """Send one command; return the single state reply (parsed JSON; may be ``{"error":...}``)."""
        if self._sock is None:
            raise ProtocolError("not connected")
        self._expect_quiet(0.0, f"before command {command!r}")
        self.seq += 1
        seq = self.seq
        self.commands_sent += 1
        self._send({"t": "cmd", "seq": seq, "cmd": command})
        n_before: Optional[int] = None
        reply: Optional[dict] = None
        deadline = time.time() + self.reply_timeout_s
        while n_before is None or reply is None:
            ev = self._get_event(deadline, f"reply to command {seq} {command!r}")
            if ev["t"] == "sent":
                if ev["seq"] != seq:
                    raise ProtocolError(f"ack for seq {ev['seq']} while waiting for {seq}")
                n_before = ev["n_before"]
            elif ev["t"] == "game":
                if reply is not None:
                    self._save_message("duplicate", reply["line"], ev["line"])
                    raise DuplicateReply(f"second reply to command {seq} {command!r}: {ev['line'][:300]}")
                reply = ev
            else:
                raise ProtocolError(f"unexpected event {ev}")
        assert n_before is not None and reply is not None
        if reply["n"] <= n_before:
            raise UnsolicitedMessage(f"message n={reply['n']} predates command {seq} (n_before={n_before}): "
                                     f"{reply['line'][:300]}")
        self._expect_quiet(self.settle_s, f"after reply to command {seq} {command!r}")
        state = self._parse(reply)
        self._check_recorder(state, command)
        return state

    def _check_recorder(self, state: dict, command: Optional[str]) -> None:
        """Prove the reply belongs to this command and that truth conditions held, from the recorder's own counters.

        CommunicationMod's error replies carry no recorder object; the next normal reply's counter covers them
        (the recorder counts a command before CommunicationMod validates it)."""
        if not self.require_recorder or "error" in state:
            return
        rec = state.get("recorder")
        if not isinstance(rec, dict):
            raise RecorderCheckFailed(f"reply has no recorder object (seq {self.seq})")
        problems = []
        if rec.get("commands_received") != self.commands_sent:
            problems.append(f"recorder saw {rec.get('commands_received')} commands, driver sent {self.commands_sent}")
        if command is not None and rec.get("last_command") != command:
            problems.append(f"recorder's last command {rec.get('last_command')!r} != {command!r}")
        if rec.get("basemod_fixes_enabled") is not False:
            problems.append(f"BaseMod gameplay fixes are on ({rec.get('basemod_fixes_enabled')!r}): truth not vanilla")
        screen_name = (state.get("game_state") or {}).get("screen_name")
        if screen_name in ("SETTINGS", "INPUT_SETTINGS"):
            problems.append(f"settings screen {screen_name} open: someone touched the game window (manual interference)")
        fd = rec.get("frame_delta")
        if not isinstance(fd, (int, float)) or abs(fd - 1.0 / 60.0) > 1e-6:
            problems.append(f"frame time not pinned to 1/60 s ({fd!r}): timed gameplay draws follow the wall clock")
        if rec.get("pending_state_effects"):
            problems.append(f"state sent while state-changing effects pending: {rec['pending_state_effects']}")
        want_sites = (self.verified.get("recorder_sites") or {}).get("sha256")
        if rec.get("recorder_sites_sha256") != want_sites:
            problems.append(f"recorder sites sha256 {rec.get('recorder_sites_sha256')} != {want_sites}")
        if problems:
            raise RecorderCheckFailed(f"seq {self.seq}: " + "; ".join(problems))

    def check_totals(self) -> None:
        """Total game messages must equal 1 (menu state) + commands sent."""
        self._expect_quiet(max(self.settle_s, 0.5), "final quiet check")
        expected = (1 if self.menu_state is not None else 0) + self.commands_sent
        if self.game_messages != expected:
            raise ProtocolError(f"game sent {self.game_messages} messages for {self.commands_sent} commands "
                                f"(expected {expected})")

    # -- internals -------------------------------------------------------------------------------------------------
    def _send(self, obj: Any) -> None:
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        with self._send_lock:
            assert self._sock is not None
            self._sock.sendall(data)

    def _accept_relay(self) -> None:
        assert self._listener is not None and self.game is not None
        deadline = time.time() + self.startup_timeout_s
        self._listener.settimeout(1.0)
        while True:
            if not self.game.alive():
                raise GameDied(f"game exited before the relay connected (rc={self.game.popen.returncode})")
            if time.time() > deadline:
                raise ProtocolError("timed out waiting for the relay to connect")
            try:
                conn, _ = self._listener.accept()
                break
            except socket.timeout:
                continue
        conn.settimeout(None)
        self._sock = conn
        self._reader = threading.Thread(target=self._read_loop, args=(conn,), daemon=True)
        self._reader.start()
        hello = self._get_event(deadline, "relay hello")
        if hello.get("t") != "hello" or hello.get("token") != self._token:
            raise ProtocolError(f"bad relay hello: {hello}")
        self.relay_encoding = hello.get("enc")

    def _read_loop(self, conn: socket.socket) -> None:
        try:
            for raw in conn.makefile("rb"):
                self._events.put(json.loads(raw.decode("utf-8")))
        except (OSError, ValueError) as e:
            self._events.put({"t": "closed", "why": repr(e)})
            return
        self._events.put({"t": "closed", "why": "eof"})

    def _get_event(self, deadline: float, what: str) -> dict:
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise DroppedReply(f"timed out waiting for {what}")
            try:
                ev = self._events.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self.game is not None and not self.game.alive():
                    raise GameDied(f"game exited while waiting for {what}")
                continue
            if ev["t"] in ("eof", "closed"):
                raise GameDied(f"relay/game connection closed while waiting for {what}: {ev}")
            if ev["t"] == "game":
                if ev["n"] != self.game_messages + 1:
                    raise ProtocolError(f"game message numbering gap: got n={ev['n']}, expected {self.game_messages + 1}")
                self.game_messages = ev["n"]
            return ev

    def _next_game_event(self, timeout_s: float, what: str) -> dict:
        deadline = time.time() + timeout_s
        while True:
            ev = self._get_event(deadline, what)
            if ev["t"] == "game":
                return ev
            if ev["t"] != "hello":
                raise ProtocolError(f"unexpected event while waiting for {what}: {ev}")

    def _expect_quiet(self, wait_s: float, where: str) -> None:
        """No game message may arrive in the next ``wait_s`` seconds (and none may be queued now)."""
        deadline = time.time() + wait_s
        while True:
            try:
                ev = self._events.get(timeout=max(0.0, deadline - time.time()) or 0.0001)
            except queue.Empty:
                return
            if ev["t"] in ("eof", "closed"):
                raise GameDied(f"connection closed {where}: {ev}")
            if ev["t"] == "game":
                self.game_messages = max(self.game_messages, ev["n"])
                self._save_message("extra", ev["line"])
                raise (DuplicateReply if self.commands_sent else UnsolicitedMessage)(
                    f"extra game message {where}: {ev['line'][:300]}")
            raise ProtocolError(f"unexpected event {where}: {ev}")

    def _save_message(self, kind: str, *lines: str) -> None:
        """Keep the full text of messages behind a protocol error (the exception text is cut to 300 chars)."""
        log_dir = getattr(self, "log_dir", None)
        if log_dir is None:
            return
        path = log_dir / f"protocol-{kind}-{self.seq:05d}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _parse(ev: dict) -> dict:
        try:
            obj = json.loads(ev["line"])
        except ValueError as e:
            raise ProtocolError(f"game message n={ev['n']} is not JSON: {ev['line'][:300]!r}") from e
        if not isinstance(obj, dict):
            raise ProtocolError(f"game message n={ev['n']} is not an object")
        return obj
