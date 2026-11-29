"""Core unit tests for the `octophone` Python SDK (zero optional extras required)."""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

from octophone import DEFAULT_URL, Octophone


class TestOctophoneClient(unittest.IsolatedAsyncioTestCase):
    def test_defaults_to_production_url_and_realtime_mode(self) -> None:
        with patch.dict(os.environ, {"OCTOPHONE_TOKEN": "op_bot_test"}, clear=True):
            bot = Octophone()
            self.assertEqual(bot.token, "op_bot_test")
            self.assertEqual(bot.url, DEFAULT_URL)
            self.assertEqual(bot.url, "wss://api.octophone.dev/bot/v1")
            self.assertEqual(bot.capabilities, {"mode": "realtime", "audio": True, "cards": True})

    def test_respects_octophone_url_and_explicit_token(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OCTOPHONE_TOKEN": "op_env",
                "OCTOPHONE_URL": "ws://localhost:4050/bot/v1",
            },
            clear=True,
        ):
            bot = Octophone("op_explicit")
            self.assertEqual(bot.token, "op_explicit")
            self.assertEqual(bot.url, "ws://localhost:4050/bot/v1")
            self.assertEqual(bot.capabilities, {"mode": "realtime", "audio": True, "cards": True})

    def test_does_not_fall_back_to_bot_token(self) -> None:
        with patch.dict(os.environ, {"BOT_TOKEN": "op_legacy"}, clear=True):
            with self.assertRaises(ValueError):
                Octophone()

    def test_requires_token(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                Octophone()

    async def test_card_action_dispatch_and_reply(self) -> None:
        sent: list[dict] = []
        bot = Octophone("op_bot_test")

        async def fake_send(payload: dict) -> None:
            sent.append(payload)

        bot.send = fake_send  # type: ignore[method-assign]

        done_event = asyncio.Event()

        @bot.on_card_action
        async def handle(action) -> None:
            await action.say(f"Approved: {action.action_id}")
            done_event.set()

        await bot._dispatch(
            {
                "type": "card.action",
                "thread_id": "th_1",
                "call_id": "c_1",
                "message_id": "m_1",
                "action_id": "promote",
            }
        )
        await asyncio.wait_for(done_event.wait(), timeout=2.0)

        self.assertEqual(
            sent,
            [{"type": "call.say", "call_id": "c_1", "text": "Approved: promote"}],
        )


if __name__ == "__main__":
    unittest.main()
