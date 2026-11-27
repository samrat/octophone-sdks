#!/usr/bin/env python3
"""Minimal Gemini Live + Octophone voice agent (zero frameworks)."""

import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dotenv import load_dotenv  # noqa: E402
from octophone import Octophone  # noqa: E402
from octophone.gemini import DEFAULT_MODEL, bridge_gemini_live  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

bot = Octophone(mode="realtime")


@bot.on_connected
def on_connected(info):
    print(f'Connected "{info.get("name")}" (@{info.get("handle")}) — tap Call in Octophone to talk.')


@bot.on_call_started
async def on_call(ev):
    peer = await bot.join_webrtc(ev["call_id"])
    await bridge_gemini_live(
        peer,
        model=os.environ.get("OCTOPHONE_GEMINI_LIVE_MODEL", DEFAULT_MODEL),
        voice=os.environ.get("OCTOPHONE_GEMINI_VOICE", "Charon"),
    )


if __name__ == "__main__":
    asyncio.run(bot.run())
