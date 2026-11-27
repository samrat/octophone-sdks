#!/usr/bin/env python3
"""Minimal OpenAI Live (`gpt-live-1.1`) + Octophone voice agent (zero frameworks)."""

import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dotenv import load_dotenv  # noqa: E402
from octophone import Octophone  # noqa: E402
from octophone.openai import DEFAULT_MODEL, DEFAULT_VOICE, bridge_openai_live  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

bot = Octophone(mode="realtime")


@bot.on_connected
def on_connected(info):
    print(f'Connected "{info.get("name")}" (@{info.get("handle")}) — tap Call in Octophone to talk.')


@bot.on_call_started
async def on_call(ev):
    peer = await bot.join_webrtc(ev["call_id"])
    await bridge_openai_live(
        peer,
        model=os.environ.get("OCTOPHONE_OPENAI_LIVE_MODEL", DEFAULT_MODEL),
        voice=os.environ.get("OCTOPHONE_OPENAI_VOICE", DEFAULT_VOICE),
    )


if __name__ == "__main__":
    asyncio.run(bot.run())
