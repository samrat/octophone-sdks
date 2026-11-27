#!/usr/bin/env python3
"""Minimal LiveKit Agents + Gemini Live voice agent on Octophone."""

import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dotenv import load_dotenv  # noqa: E402
from livekit.agents import Agent, AgentSession  # noqa: E402
from livekit.plugins.google.realtime import RealtimeModel  # noqa: E402

from octophone import Octophone  # noqa: E402
from octophone.livekit import OctophoneIO  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

SYSTEM_PROMPT = "You are a concise voice assistant. Keep replies to 1-2 short spoken sentences."


def build_session() -> AgentSession:
    return AgentSession(
        llm=RealtimeModel(
            model=os.environ.get("OCTOPHONE_GEMINI_LIVE_MODEL", "gemini-3.8-live"),
            api_key=os.environ.get("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"],
            api_version="v1beta",
            voice=os.environ.get("OCTOPHONE_GEMINI_VOICE", "Charon"),
            instructions=SYSTEM_PROMPT,
        ),
        vad=None,
        turn_handling={
            "turn_detection": "realtime_llm",
            "interruption": {"resume_false_interruption": False},
        },
    )


bot = Octophone(mode="realtime")


@bot.on_connected
def on_connected(info):
    print(f'Connected "{info.get("name")}" (@{info.get("handle")}) — tap Call in Octophone to talk.')


@bot.on_call_started
async def on_call(ev):
    io = OctophoneIO(bot=bot, call_id=ev["call_id"])
    session = build_session()
    io.attach(session)
    try:
        await io.join()
        await session.start(agent=Agent(instructions=SYSTEM_PROMPT))
        session.generate_reply(instructions="Greet the user briefly.")
        await io.wait_for_disconnect()
    finally:
        await session.aclose()
        await io.aclose()


if __name__ == "__main__":
    asyncio.run(bot.run())
