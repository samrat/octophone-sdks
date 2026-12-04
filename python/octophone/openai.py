"""
Minimal drop-in OpenAI Live WebRTC bridge for Octophone.

Pipes 48 kHz Opus audio from a `WebRTCCallSession` straight to OpenAI's
Live WebSocket API (`wss://api.openai.com/v1/live/sessions`, `gpt-live-1.1`),
with full-duplex audio, barge-in, state indicators, tool calls, and
transcript mirroring:

    @bot.on_call_started
    async def on_call(ev):
        peer = await bot.join_webrtc(ev["call_id"])
        await bridge_openai_live(peer)

Requires: `pip install octophone[openai]` (`aiortc av numpy websockets`)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

import av
import numpy as np
import websockets

from octophone import Octophone
from octophone.webrtc import WebRTCCallSession

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-live-1.1"
DEFAULT_VOICE = "marin"
DEFAULT_SAMPLE_RATE = 24_000
DEFAULT_LIVE_URL = "wss://api.openai.com/v1/live/sessions"

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant connected via Octophone. "
    "Keep spoken replies short and natural (1-2 sentences, no markdown)."
)

# Idle pauses used to commit append-only full-duplex transcript/audio bursts.
ASSISTANT_IDLE_SECONDS = 0.6
USER_IDLE_SECONDS = 0.8

ToolCallHandler = Callable[[Any, Any], Awaitable[dict[str, Any] | None]]
SessionReadyHandler = Callable[[Any], Awaitable[None] | None]
TranscriptHandler = Callable[[str, str], Awaitable[None] | None]


async def _maybe_await(value: Any) -> None:
    if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
        await value


async def inject_openai_context(
    ws: Any,
    text: str,
    *,
    speak_now: bool = True,
) -> None:
    """Inject live text context into an active OpenAI Live session."""
    cleaned = text.strip()
    if not cleaned:
        return
    if not speak_now:
        cleaned = f"[Background context — do not interrupt unless relevant] {cleaned}"
    await _ws_send_json(
        ws,
        {
            "type": "session.commentary.append",
            "delegation_id": None,
            "content": cleaned,
        },
    )


def build_session_start(
    *,
    model: str = DEFAULT_MODEL,
    voice: str = DEFAULT_VOICE,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    instructions: str = DEFAULT_SYSTEM_PROMPT,
    delegation: dict[str, Any] | None = None,
    initial_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI Live `session.start` frame for WebSocket PCM16 audio."""
    if sample_rate not in (16_000, 24_000):
        raise ValueError(f"OpenAI Live sample_rate must be 16000 or 24000, got {sample_rate}")

    model_name = model.removeprefix("openai:")
    session: dict[str, Any] = {
        "model": model_name,
        "audio": {
            "format": {"type": "audio/pcm", "rate": sample_rate},
            "output": {"voice": voice},
        },
    }
    if instructions:
        session["instructions"] = instructions
    if delegation is not None:
        session["delegation"] = delegation
    if initial_items:
        session["initial_items"] = initial_items

    return {"type": "session.start", "session": session}


async def _ws_send_json(ws: Any, payload: dict[str, Any]) -> None:
    await ws.send(json.dumps(payload))


async def pump_audio_to_openai(
    track: Any,
    ws: Any,
    stop: asyncio.Event,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> None:
    """Resample incoming 48 kHz Opus WebRTC audio to 24 kHz (or 16 kHz) mono PCM16 and stream to OpenAI Live."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    try:
        while not stop.is_set():
            av_frame = await track.recv()
            for resampled in resampler.resample(av_frame):
                pcm = resampled.to_ndarray().astype(np.int16, copy=False).tobytes()
                if not pcm:
                    continue
                await _ws_send_json(
                    ws,
                    {
                        "type": "session.input_audio.append",
                        "audio": base64.b64encode(pcm).decode("ascii"),
                    },
                )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug("[octophone openai] audio input pump stopped: %s", exc)


async def pump_openai_to_octophone(
    bot: Octophone,
    peer: WebRTCCallSession,
    call_id: str,
    ws: Any,
    stop: asyncio.Event,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    greeting: str | None = None,
    mirror_transcripts: bool = True,
    on_tool_call: ToolCallHandler | None = None,
    on_session_ready: SessionReadyHandler | None = None,
    on_transcript: TranscriptHandler | None = None,
    assistant_idle_s: float = ASSISTANT_IDLE_SECONDS,
    user_idle_s: float = USER_IDLE_SECONDS,
) -> None:
    """Stream OpenAI Live PCM16 audio -> Octophone 48 kHz Opus track + transcripts, barge-in & tools."""
    user_transcript_parts: list[str] = []
    bot_transcript_parts: list[str] = []
    speaking = False
    greeting_sent = False
    assistant_idle_task: asyncio.Task[Any] | None = None
    user_idle_task: asyncio.Task[Any] | None = None

    async def flush_user_transcript() -> None:
        text = "".join(user_transcript_parts).strip()
        user_transcript_parts.clear()
        if not text:
            return
        if on_transcript is not None:
            try:
                await _maybe_await(on_transcript("user", text))
            except Exception:
                pass
        if not mirror_transcripts:
            return
        try:
            await bot.send_transcript(call_id, text, role="user", final=True)
        except Exception:
            pass

    async def flush_bot_transcript() -> None:
        text = "".join(bot_transcript_parts).strip()
        bot_transcript_parts.clear()
        if not text:
            return
        if on_transcript is not None:
            try:
                await _maybe_await(on_transcript("bot", text))
            except Exception:
                pass
        if not mirror_transcripts:
            return
        try:
            await bot.send_transcript(call_id, text, role="bot", final=True)
        except Exception:
            pass

    def _reset_assistant_idle() -> None:
        nonlocal assistant_idle_task
        if assistant_idle_task is not None and not assistant_idle_task.done():
            assistant_idle_task.cancel()

        async def _commit_assistant() -> None:
            nonlocal speaking
            await asyncio.sleep(assistant_idle_s)
            if speaking:
                speaking = False
                await bot.set_state(call_id, "listening", "Listening")
            await flush_bot_transcript()

        assistant_idle_task = asyncio.create_task(_commit_assistant())

    def _reset_user_idle() -> None:
        nonlocal user_idle_task
        if user_idle_task is not None and not user_idle_task.done():
            user_idle_task.cancel()

        async def _commit_user() -> None:
            await asyncio.sleep(user_idle_s)
            await flush_user_transcript()

        user_idle_task = asyncio.create_task(_commit_user())

    try:
        async for raw in ws:
            if stop.is_set():
                break

            msg = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            kind = msg.get("type") or ""

            if kind == "session.started":
                if on_session_ready is not None:
                    await _maybe_await(on_session_ready(ws))
                if greeting and not greeting_sent:
                    greeting_sent = True
                    await _ws_send_json(
                        ws,
                        {
                            "type": "session.commentary.append",
                            "delegation_id": None,
                            "content": greeting,
                        },
                    )

            elif kind == "session.output_audio.delta":
                delta = msg.get("delta")
                if delta:
                    pcm = base64.b64decode(delta)
                    if pcm:
                        if not speaking:
                            speaking = True
                            await bot.set_state(call_id, "speaking", "Speaking")
                        if peer.audio_track is not None:
                            peer.audio_track.write_pcm(pcm, sample_rate=sample_rate, num_channels=1)
                        _reset_assistant_idle()

            elif kind == "session.input_transcript.delta":
                delta = msg.get("delta")
                if delta:
                    # Full-duplex barge-in: user started speaking while assistant audio is buffered.
                    if speaking or (peer.audio_track is not None and peer.audio_track.buffered_ms > 0):
                        if peer.audio_track is not None:
                            peer.audio_track.clear()
                        if speaking:
                            speaking = False
                            await bot.set_state(call_id, "listening", "Listening")
                        await flush_bot_transcript()
                    user_transcript_parts.append(delta)
                    _reset_user_idle()

            elif kind == "session.output_transcript.delta":
                delta = msg.get("delta")
                if delta:
                    bot_transcript_parts.append(delta)
                    _reset_assistant_idle()

            elif kind == "response.event" and on_tool_call is not None:
                inner = msg.get("event") or {}
                if inner.get("type") == "response.output_item.done":
                    item = inner.get("item") or inner.get("output_item") or {}
                    if item.get("type") == "function_call" and item.get("name"):
                        fc_id = item.get("call_id") or item.get("id") or ""
                        raw_args = item.get("arguments") or "{}"
                        try:
                            parsed_args = (
                                json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            )
                        except json.JSONDecodeError:
                            parsed_args = {}

                        fc = SimpleNamespace(
                            id=fc_id,
                            name=item["name"],
                            args=parsed_args if isinstance(parsed_args, dict) else {},
                        )
                        result = await on_tool_call(fc, ws)
                        if result is not None and fc.id:
                            output_str = result if isinstance(result, str) else json.dumps(result)
                            await _ws_send_json(
                                ws,
                                {
                                    "type": "response.item.create",
                                    "item": {
                                        "type": "function_call_output",
                                        "call_id": fc.id,
                                        "output": output_str,
                                    },
                                },
                            )
                            await _ws_send_json(ws, {"type": "response.create"})

            elif kind == "session.closed":
                stop.set()
                break

            elif kind == "error":
                logger.warning("[octophone openai] server error on %s: %s", call_id, msg.get("error"))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if not stop.is_set():
            logger.exception("[octophone openai] receive error on %s: %s", call_id, exc)
    finally:
        for t in (assistant_idle_task, user_idle_task):
            if t is not None and not t.done():
                t.cancel()
        await flush_user_transcript()
        await flush_bot_transcript()


async def _run_bridge(
    peer: WebRTCCallSession,
    ws: Any,
    *,
    session_start: dict[str, Any] | None,
    sample_rate: int,
    greeting: str | None,
    mirror_transcripts: bool,
    on_tool_call: ToolCallHandler | None,
    on_session_ready: SessionReadyHandler | None = None,
    on_transcript: TranscriptHandler | None = None,
    assistant_idle_s: float,
    user_idle_s: float,
) -> None:
    stop = asyncio.Event()
    pump_tasks: list[asyncio.Task[Any]] = []
    seen_track_ids: set[int] = set()

    def _attach_track(track: Any) -> None:
        if id(track) in seen_track_ids:
            return
        seen_track_ids.add(id(track))
        if track.kind == "audio":
            pump_tasks.append(
                asyncio.create_task(
                    pump_audio_to_openai(track, ws, stop, sample_rate=sample_rate)
                )
            )

    unsub_track = peer.on("track", _attach_track)
    unsub_closed = peer.on("closed", lambda *_args: stop.set())

    try:
        if peer._closed:
            return

        if session_start is not None:
            await _ws_send_json(ws, session_start)

        for existing in list(peer.tracks):
            _attach_track(existing)

        pump_tasks.append(
            asyncio.create_task(
                pump_openai_to_octophone(
                    peer.bot,
                    peer,
                    peer.call_id,
                    ws,
                    stop,
                    sample_rate=sample_rate,
                    greeting=greeting,
                    mirror_transcripts=mirror_transcripts,
                    on_tool_call=on_tool_call,
                    on_session_ready=on_session_ready,
                    on_transcript=on_transcript,
                    assistant_idle_s=assistant_idle_s,
                    user_idle_s=user_idle_s,
                )
            )
        )

        await stop.wait()
    finally:
        stop.set()
        unsub_track()
        unsub_closed()
        for task in pump_tasks:
            if not task.done():
                task.cancel()
        if pump_tasks:
            await asyncio.gather(*pump_tasks, return_exceptions=True)
        try:
            await _ws_send_json(ws, {"type": "session.close"})
        except Exception:
            pass


async def bridge_openai_live(
    peer: WebRTCCallSession,
    *,
    ws: Any = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    voice: str = DEFAULT_VOICE,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    instructions: str = DEFAULT_SYSTEM_PROMPT,
    delegation: dict[str, Any] | None = None,
    initial_items: list[dict[str, Any]] | None = None,
    session_start: dict[str, Any] | None = None,
    greeting: str | None = "Greet the user briefly in one short sentence and ask how you can help.",
    mirror_transcripts: bool = True,
    on_tool_call: ToolCallHandler | None = None,
    on_session_ready: SessionReadyHandler | None = None,
    on_transcript: TranscriptHandler | None = None,
    url: str | None = None,
    assistant_idle_s: float = ASSISTANT_IDLE_SECONDS,
    user_idle_s: float = USER_IDLE_SECONDS,
    leave_on_exit: bool = True,
) -> None:
    """
    Bridge an Octophone `WebRTCCallSession` directly to OpenAI Live until the call ends.

    Pass an already-open Live WebSocket via `ws=...`, or omit `ws` to connect
    automatically to `wss://api.openai.com/v1/live/sessions` using `OPENAI_API_KEY`.
    """
    try:
        await peer.bot.set_state(peer.call_id, "listening", "OpenAI Live · WebRTC")

        start_payload = (
            session_start
            if session_start is not None
            else build_session_start(
                model=model,
                voice=voice,
                sample_rate=sample_rate,
                instructions=instructions,
                delegation=delegation,
                initial_items=initial_items,
            )
        )

        if ws is not None:
            await _run_bridge(
                peer,
                ws,
                session_start=session_start,
                sample_rate=sample_rate,
                greeting=greeting,
                mirror_transcripts=mirror_transcripts,
                on_tool_call=on_tool_call,
                on_session_ready=on_session_ready,
                on_transcript=on_transcript,
                assistant_idle_s=assistant_idle_s,
                user_idle_s=user_idle_s,
            )
        else:
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("Set OPENAI_API_KEY in your environment.")

            live_url = url or os.environ.get("OCTOPHONE_OPENAI_LIVE_URL", DEFAULT_LIVE_URL)
            headers = {"Authorization": f"Bearer {key}"}

            async with websockets.connect(live_url, additional_headers=headers) as live_ws:
                await _run_bridge(
                    peer,
                    live_ws,
                    session_start=start_payload,
                    sample_rate=sample_rate,
                    greeting=greeting,
                    mirror_transcripts=mirror_transcripts,
                    on_tool_call=on_tool_call,
                    on_session_ready=on_session_ready,
                    on_transcript=on_transcript,
                    assistant_idle_s=assistant_idle_s,
                    user_idle_s=user_idle_s,
                )
    finally:
        if leave_on_exit:
            await peer.leave()


bridge_openai_realtime = bridge_openai_live

__all__ = [
    "ASSISTANT_IDLE_SECONDS",
    "DEFAULT_LIVE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_VOICE",
    "USER_IDLE_SECONDS",
    "bridge_openai_live",
    "bridge_openai_realtime",
    "build_session_start",
    "inject_openai_context",
    "pump_audio_to_openai",
    "pump_openai_to_octophone",
]
