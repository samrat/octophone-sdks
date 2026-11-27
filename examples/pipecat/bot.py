#!/usr/bin/env python3
"""Minimal Pipecat + Gemini Live voice agent on Octophone."""

import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dotenv import load_dotenv  # noqa: E402
from pipecat.frames.frames import LLMMessagesAppendFrame  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
)
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService  # noqa: E402
from pipecat.workers.runner import WorkerRunner  # noqa: E402

from octophone import Octophone  # noqa: E402
from octophone.pipecat import OctophoneTransport  # noqa: E402

load_dotenv(REPO_ROOT / ".env")


def build_pipeline(transport: OctophoneTransport) -> Pipeline:
    settings = {
        "voice": os.environ.get("OCTOPHONE_GEMINI_VOICE", "Charon"),
        "system_instruction": "You are a concise voice assistant. Keep replies to 1-2 short spoken sentences.",
    }
    if os.environ.get("OCTOPHONE_GEMINI_LIVE_MODEL"):
        settings["model"] = os.environ["OCTOPHONE_GEMINI_LIVE_MODEL"]

    llm = GeminiLiveLLMService(
        api_key=os.environ.get("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"],
        settings=GeminiLiveLLMService.Settings(**settings),
    )
    user_agg, assistant_agg = LLMContextAggregatorPair(LLMContext())
    return Pipeline([transport.input(), user_agg, llm, transport.output(), assistant_agg])


bot = Octophone(mode="realtime")


@bot.on_connected
def on_connected(info):
    print(f'Connected "{info.get("name")}" (@{info.get("handle")}) — tap Call in Octophone to talk.')


@bot.on_call_started
async def on_call(ev):
    transport = OctophoneTransport(bot=bot, call_id=ev["call_id"])
    worker = PipelineWorker(
        build_pipeline(transport),
        params=PipelineParams(
            audio_in_sample_rate=16_000,
            audio_out_sample_rate=24_000,
            allow_interruptions=True,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_t, _client):
        await worker.queue_frames(
            [LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Greet the user briefly."}], run_llm=True)]
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_t, _client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        await transport._teardown_call()


if __name__ == "__main__":
    asyncio.run(bot.run())
