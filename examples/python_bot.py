#!/usr/bin/env python3
"""Minimal Python Octophone echo bot (pip install octophone)."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from octophone import Octophone  # noqa: E402

bot = Octophone()


@bot.on_turn
async def handle(turn):
    print(f"[{turn.channel}] You: {turn.text}")
    await turn.delta(f"Heard you say: {turn.text}")
    await turn.done()


if __name__ == "__main__":
    asyncio.run(bot.run())
