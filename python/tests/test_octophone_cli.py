"""Unit tests for the `octophone` CLI (`uvx octophone ...`)."""

from __future__ import annotations

import asyncio
import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any
from unittest.mock import patch

from octophone import CardAction
from octophone.cli import (
    EXIT_ERROR,
    EXIT_NO_ANSWER,
    EXIT_OK,
    _run_command,
    build_parser,
    parse_card_actions,
)


class FakeAudioTrack:
    def __init__(self) -> None:
        self.writes: list[tuple[bytes, int, int]] = []
        self.buffered_ms = 0.0

    def write_pcm(self, pcm: bytes, sample_rate: int, num_channels: int = 1) -> None:
        self.writes.append((pcm, sample_rate, num_channels))

    async def write_pcm_async(self, pcm: bytes, sample_rate: int, num_channels: int = 1) -> bool:
        self.writes.append((pcm, sample_rate, num_channels))
        return True


class FakePeer:
    def __init__(self, bot: Any, call_id: str) -> None:
        self.bot = bot
        self.call_id = call_id
        self.audio_track = FakeAudioTrack()
        self.tracks: list[Any] = []
        self._listeners: dict[str, list[Any]] = {}
        self._closed = False
        self.left = False

    def on(self, event: str, fn: Any):
        self._listeners.setdefault(event, []).append(fn)
        return lambda: self._listeners[event].remove(fn) if fn in self._listeners[event] else None

    def emit(self, event: str, *args: Any) -> None:
        for fn in list(self._listeners.get(event, [])):
            fn(*args)

    async def leave(self, **_kwargs: Any) -> None:
        self.left = True
        self._closed = True


class FakeBot:
    def __init__(self, *, ring_outcome: str = "answer", card_action_id: str | None = None) -> None:
        self.token = "op_bot_test"
        self.url = "ws://localhost:4000/bot/v1"
        self.bot_info = {"name": "Ops Bot", "handle": "ops"}
        self.ring_outcome = ring_outcome
        self.card_action_id = card_action_id
        self.sent_cards: list[dict[str, Any]] = []
        self.ended_calls: list[str] = []
        self.ring_reasons: list[str | None] = []
        self._call_started = None
        self._call_ended = None
        self._card_action = None
        self.peer: FakePeer | None = None

    def on_call_started(self, fn):
        self._call_started = fn
        return fn

    def on_call_ended(self, fn):
        self._call_ended = fn
        return fn

    def on_card_action(self, fn):
        self._card_action = fn
        return fn

    async def connect(self, timeout: float = 15.0) -> dict[str, Any]:
        return self.bot_info

    async def close(self) -> None:
        return None

    async def set_state(self, call_id: str | None, state: str, label: str | None = None) -> None:
        return None

    async def ring(self, greeting: str | None = None, reason: str | None = None, kind: str = "conversation") -> dict[str, Any]:
        self.ring_reasons.append(reason)
        call_id = "call_123"
        if self.ring_outcome == "decline":
            asyncio.get_running_loop().call_soon(
                lambda: self._call_ended and self._call_ended({"call_id": call_id, "reason": "declined"})
            )
        elif self.ring_outcome == "answer":
            asyncio.get_running_loop().call_soon(
                lambda: self._call_started and self._call_started({"call_id": call_id})
            )
        return {"type": "call.ringing", "call_id": call_id}

    async def join_webrtc(self, call_id: str, **_kwargs: Any) -> FakePeer:
        peer = FakePeer(self, call_id)
        self.peer = peer
        if self.card_action_id is None:
            asyncio.get_running_loop().call_later(0.02, lambda: peer.emit("closed", call_id, "ended"))
        return peer

    async def send_card(
        self,
        title: str,
        body: str = "",
        actions: list[dict[str, str]] | None = None,
        *,
        call_id: str | None = None,
        text: str = "",
    ) -> None:
        self.sent_cards.append({"title": title, "body": body, "actions": actions, "call_id": call_id})
        if self.card_action_id and self._card_action:
            action = CardAction(
                thread_id="th_1",
                call_id=call_id,
                message_id="msg_1",
                action_id=self.card_action_id,
                _bot=self,  # type: ignore[arg-type]
            )
            asyncio.get_running_loop().call_later(0.01, lambda: self._card_action(action))

    async def end_call(self, call_id: str, reason: str = "normal") -> dict[str, Any]:
        self.ended_calls.append(call_id)
        if self.peer is not None:
            self.peer.emit("closed", call_id, reason)
        return {"type": "call.ended", "call_id": call_id}


class TestOctophoneCLI(unittest.IsolatedAsyncioTestCase):
    def test_parser_subcommands_and_flags(self) -> None:
        parser = build_parser()

        echo_args = parser.parse_args(["echo", "--ring"])
        self.assertEqual(echo_args.command, "echo")
        self.assertEqual(echo_args.ring, "")

        bridge_args = parser.parse_args(["bridge", "--openai", "--ring", "Deploy ready?"])
        self.assertEqual(bridge_args.command, "bridge")
        self.assertTrue(bridge_args.openai)
        self.assertEqual(bridge_args.ring, "Deploy ready?")

        call_args = parser.parse_args(
            ["call", "--ring", "CI Alert", "--stdin", "--rate", "24000", "--card", "Promote?", "--actions", "Approve,Rollback"]
        )
        self.assertEqual(call_args.command, "call")
        self.assertTrue(call_args.stdin)
        self.assertEqual(call_args.rate, 24000)
        self.assertEqual(call_args.ring, "CI Alert")
        self.assertEqual(call_args.card, "Promote?")

    def test_parse_card_actions(self) -> None:
        self.assertEqual(
            parse_card_actions("Approve, Rollback, ok:Ship It, Approve"),
            [
                {"id": "approve", "label": "Approve"},
                {"id": "rollback", "label": "Rollback"},
                {"id": "ok", "label": "Ship It"},
                {"id": "approve_2", "label": "Approve"},
            ],
        )

    async def test_line_token_gives_helpful_error(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["echo", "--ring"])
        stderr = io.StringIO()
        with patch.dict(os.environ, {"OCTOPHONE_TOKEN": "op_line_abc"}, clear=True), redirect_stderr(stderr):
            code = await _run_command(args)
        self.assertEqual(code, EXIT_ERROR)
        self.assertIn("op_bot_", stderr.getvalue())

    async def test_missing_token_returns_error(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["echo", "--ring"])
        stderr = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(stderr):
            code = await _run_command(args)
        self.assertEqual(code, EXIT_ERROR)
        self.assertIn("OCTOPHONE_TOKEN", stderr.getvalue())

    async def test_bridge_missing_api_key_returns_error(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["bridge", "--openai", "--ring"])
        stderr = io.StringIO()
        with patch.dict(os.environ, {"OCTOPHONE_TOKEN": "op_test"}, clear=True), redirect_stderr(stderr):
            code = await _run_command(args)
        self.assertEqual(code, EXIT_ERROR)
        self.assertIn("OPENAI_API_KEY", stderr.getvalue())

    async def test_ring_declined_exits_with_code_2(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["echo", "--ring", "Test ring", "--quiet"])
        fake_bot = FakeBot(ring_outcome="decline")
        with patch("octophone.cli.Octophone", return_value=fake_bot):
            code = await _run_command(args)
        self.assertEqual(code, EXIT_NO_ANSWER)
        self.assertEqual(fake_bot.ring_reasons, ["Test ring"])

    async def test_echo_ring_and_answer_exits_0(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["echo", "--ring", "--quiet"])
        fake_bot = FakeBot(ring_outcome="answer")
        with patch("octophone.cli.Octophone", return_value=fake_bot):
            code = await _run_command(args)
        self.assertEqual(code, EXIT_OK)
        self.assertIsNotNone(fake_bot.peer)
        assert fake_bot.peer is not None
        self.assertTrue(fake_bot.peer.left)

    async def test_call_card_prints_action_and_hangs_up(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["call", "--ring", "Promote?", "--card", "Promote v2.4?", "--actions", "Approve,Rollback", "--quiet"]
        )
        fake_bot = FakeBot(ring_outcome="answer", card_action_id="approve")
        stdout = io.StringIO()
        with patch("octophone.cli.Octophone", return_value=fake_bot), redirect_stdout(stdout):
            code = await _run_command(args)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(stdout.getvalue().strip(), "approve")
        self.assertEqual(len(fake_bot.sent_cards), 1)
        self.assertEqual(fake_bot.sent_cards[0]["title"], "Promote v2.4?")
        self.assertEqual(fake_bot.ended_calls, ["call_123"])


if __name__ == "__main__":
    unittest.main()
