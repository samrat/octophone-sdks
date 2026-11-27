#!/usr/bin/env python3
"""Minimal single-call Octophone + LiveKit Agents + Gemini Live ring quickstart."""

import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dotenv import load_dotenv  # noqa: E402
from livekit.agents import Agent, AgentSession  # noqa: E402
from livekit.plugins.google.realtime import RealtimeModel  # noqa: E402

from octophone.livekit import OctophoneIO  # noqa: E402


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")

    io = OctophoneIO()
    session = AgentSession(
        llm=RealtimeModel(
            model=os.environ.get("OCTOPHONE_GEMINI_LIVE_MODEL", "gemini-3.8-live"),
            api_key=os.environ.get("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"],
            api_version="v1beta",
            voice=os.environ.get("OCTOPHONE_GEMINI_VOICE", "Charon"),
        ),
        vad=None,
        turn_handling={
            "turn_detection": "realtime_llm",
            "interruption": {"resume_false_interruption": False},
        },
    )
    io.attach(session)

    try:
        await io.ring(reason="LiveKit agent calling")
        await io.wait_for_call()
        await session.start(
            agent=Agent(instructions="You are a concise voice assistant. Keep replies to 1-2 short spoken sentences.")
        )
        session.generate_reply(instructions="Greet the user briefly.")
        await io.wait_for_disconnect()
    finally:
        await session.aclose()
        await io.aclose()


if __name__ == "__main__":
    asyncio.run(main())
