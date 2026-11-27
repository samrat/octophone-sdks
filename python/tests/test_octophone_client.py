"""Core unit tests for the `octophone` Python SDK (zero optional extras required)."""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

from octophone import DEFAULT_URL, Octophone


class TestOctophoneClient(unittest.IsolatedAsyncioTestCase):
    def test_defaults_to_production_url(self) -> None:
        with patch.dict(os.environ, {"OCTOPHONE_TOKEN": "op_bot_test"}, clear=True):
            bot = Octophone()
            self.assertEqual(bot.token, "op_bot_test")
            self.assertEqual(bot.url, DEFAULT_URL)
            self.assertEqual(bot.url, "wss://api.octophone.dev/bot/v1")
            self.assertEqual(bot.capabilities["mode"], "text_bridge")

    def test_respects_octophone_url_and_token_precedence(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OCTOPHONE_TOKEN": "op_primary",
                "BOT_TOKEN": "op_fallback",
                "OCTOPHONE_URL": "ws://localhost:4050/bot/v1",
            },
            clear=True,
        ):
            bot = Octophone(mode="realtime")
            self.assertEqual(bot.token, "op_primary")
            self.assertEqual(bot.url, "ws://localhost:4050/bot/v1")
            self.assertEqual(bot.capabilities, {"mode": "realtime", "audio": True, "cards": True})

    def test_falls_back_to_bot_token(self) -> None:
        with patch.dict(os.environ, {"BOT_TOKEN": "op_legacy"}, clear=True):
            bot = Octophone()
            self.assertEqual(bot.token, "op_legacy")

    def test_requires_token(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                Octophone()

    async def test_turn_dispatch_and_reply(self) -> None:
        sent: list[dict] = []
        bot = Octophone("op_bot_test")

        async def fake_send(payload: dict) -> None:
            sent.append(payload)

        bot.send = fake_send  # type: ignore[method-assign]

        done_event = asyncio.Event()

        @bot.on_turn
        async def handle(turn) -> None:
            await turn.set_state("thinking", "Working")
            await turn.delta(f"Echo: {turn.text}")
            await turn.done()
            done_event.set()

        await bot._dispatch(
            {
                "type": "turn.create",
                "turn_id": "t_1",
                "thread_id": "th_1",
                "call_id": "c_1",
                "channel": "voice",
                "user": {"name": "Samrat"},
                "input": {"text": "hello"},
            }
        )
        await asyncio.wait_for(done_event.wait(), timeout=2.0)

        self.assertEqual(
            [m["type"] for m in sent],
            ["bot.state", "reply.delta", "reply.done"],
        )
        self.assertEqual(sent[1]["text"], "Echo: hello")


if __name__ == "__main__":
    unittest.main()
