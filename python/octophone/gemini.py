"""
Minimal drop-in Gemini Live WebRTC bridge for Octophone.

Pipes 48 kHz Opus audio (and optional camera frames) from a `WebRTCCallSession`
straight to Google's Gemini Live WebSocket API (`google-genai`), with instant
barge-in, state indicators, and transcript mirroring:

    @bot.on_call_started
    async def on_call(ev):
        peer = await bot.join_webrtc(ev["call_id"])
        await bridge_gemini_live(peer)

Requires: `pip install google-genai aiortc av numpy websockets`
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
from typing import Any, Awaitable, Callable

import av
import numpy as np
from google import genai
from google.genai import types

from octophone import Octophone
from octophone.webrtc import WebRTCCallSession

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.8-live"

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant connected via Octophone. "
    "Keep spoken replies short and natural (1-2 sentences, no markdown)."
)

ToolCallHandler = Callable[[Any, Any], Awaitable[dict[str, Any] | None]]
SessionReadyHandler = Callable[[Any], Awaitable[None] | None]
TranscriptHandler = Callable[[str, str], Awaitable[None] | None]


async def _maybe_await(value: Any) -> None:
    if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
        await value


async def inject_gemini_context(
    live: Any,
    text: str,
    *,
    speak_now: bool = True,
) -> None:
    """Inject live text context into an active Gemini Live session."""
    cleaned = text.strip()
    if not cleaned:
        return
    if not speak_now and hasattr(live, "send_client_content"):
        await live.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=cleaned)]),
            turn_complete=False,
        )
        return
    await live.send_realtime_input(text=cleaned)


def build_live_config(
    *,
    voice: str = "Charon",
    system_instruction: str = DEFAULT_SYSTEM_PROMPT,
    tools: list[Any] | None = None,
) -> types.LiveConnectConfig:
    """Build a standard Gemini Live audio-in / audio-out config with transcriptions."""
    kwargs: dict[str, Any] = {
        "response_modalities": [types.Modality.AUDIO],
        "speech_config": types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
        "system_instruction": types.Content(parts=[types.Part(text=system_instruction)]),
        "input_audio_transcription": types.AudioTranscriptionConfig(),
        "output_audio_transcription": types.AudioTranscriptionConfig(),
    }
    if tools:
        kwargs["tools"] = tools
    return types.LiveConnectConfig(**kwargs)


def _parse_pcm_rate(mime_type: str, *, default: int = 24_000) -> int:
    for part in mime_type.split(";"):
        part = part.strip().lower()
        if part.startswith("rate="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                pass
    return default


async def pump_audio_to_gemini(track: Any, live: Any, stop: asyncio.Event) -> None:
    """Resample incoming 48 kHz Opus WebRTC audio to 16 kHz mono PCM16 and stream to Gemini."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
    try:
        while not stop.is_set():
            av_frame = await track.recv()
            for resampled in resampler.resample(av_frame):
                pcm = resampled.to_ndarray().astype(np.int16, copy=False).tobytes()
                if not pcm:
                    continue
                await live.send_realtime_input(
                    audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
                )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug("[octophone gemini] audio input pump stopped: %s", exc)


async def pump_video_to_gemini(
    track: Any, live: Any, stop: asyncio.Event, *, fps: float = 1.0
) -> None:
    """Throttle incoming iPhone camera frames (~1 fps) to JPEG and stream to Gemini."""
    min_interval = 1.0 / max(0.1, fps)
    last_sent = 0.0
    loop = asyncio.get_running_loop()
    try:
        while not stop.is_set():
            av_frame = await track.recv()
            now = loop.time()
            if now - last_sent < min_interval:
                continue
            last_sent = now

            img = av_frame.to_image()
            img.thumbnail((768, 768))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            await live.send_realtime_input(
                video=types.Blob(data=buf.getvalue(), mime_type="image/jpeg")
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug("[octophone gemini] video input pump stopped: %s", exc)


async def pump_gemini_to_octophone(
    bot: Octophone,
    peer: WebRTCCallSession,
    call_id: str,
    live: Any,
    stop: asyncio.Event,
    *,
    mirror_transcripts: bool = True,
    on_tool_call: ToolCallHandler | None = None,
    on_transcript: TranscriptHandler | None = None,
) -> None:
    """Stream Gemini Live 24 kHz PCM16 audio -> Octophone 48 kHz Opus track + transcripts & barge-in."""
    user_transcript_parts: list[str] = []
    bot_transcript_parts: list[str] = []
    speaking = False

    async def flush_transcripts() -> None:
        if user_transcript_parts:
            text = "".join(user_transcript_parts).strip()
            user_transcript_parts.clear()
            if text:
                if on_transcript is not None:
                    try:
                        await _maybe_await(on_transcript("user", text))
                    except Exception:
                        pass
                if mirror_transcripts:
                    try:
                        await bot.send_transcript(call_id, text, role="user", final=True)
                    except Exception:
                        pass
        if bot_transcript_parts:
            text = "".join(bot_transcript_parts).strip()
            bot_transcript_parts.clear()
            if text:
                if on_transcript is not None:
                    try:
                        await _maybe_await(on_transcript("bot", text))
                    except Exception:
                        pass
                if mirror_transcripts:
                    try:
                        await bot.send_transcript(call_id, text, role="bot", final=True)
                    except Exception:
                        pass

    try:
        while not stop.is_set():
            # `live.receive()` yields until `turn_complete`, then exits — loop across turns.
            async for msg in live.receive():
                if stop.is_set():
                    break

                sc = getattr(msg, "server_content", None)
                if sc is not None:
                    if getattr(sc, "interrupted", False):
                        if peer.audio_track is not None:
                            peer.audio_track.clear()
                        if speaking:
                            speaking = False
                            await bot.set_state(call_id, "listening", "Listening")
                        await flush_transcripts()

                    in_tx = getattr(sc, "input_transcription", None)
                    if in_tx and getattr(in_tx, "text", None):
                        user_transcript_parts.append(in_tx.text)

                    out_tx = getattr(sc, "output_transcription", None)
                    if out_tx and getattr(out_tx, "text", None):
                        bot_transcript_parts.append(out_tx.text)

                    model_turn = getattr(sc, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and inline.data:
                                mime = inline.mime_type or "audio/pcm;rate=24000"
                                if mime.startswith("audio/pcm"):
                                    rate = _parse_pcm_rate(mime, default=24_000)
                                    if not speaking:
                                        speaking = True
                                        await bot.set_state(call_id, "speaking", "Speaking")
                                    if peer.audio_track is not None:
                                        peer.audio_track.write_pcm(
                                            inline.data, sample_rate=rate, num_channels=1
                                        )

                    if getattr(sc, "turn_complete", False):
                        if speaking:
                            speaking = False
                            await bot.set_state(call_id, "listening", "Listening")
                        await flush_transcripts()

                tc = getattr(msg, "tool_call", None)
                if tc and getattr(tc, "function_calls", None) and on_tool_call is not None:
                    responses: list[types.FunctionResponse] = []
                    for fc in tc.function_calls:
                        result = await on_tool_call(fc, live)
                        if result is not None:
                            responses.append(
                                types.FunctionResponse(
                                    id=fc.id,
                                    name=fc.name,
                                    response=result,
                                )
                            )
                    if responses:
                        await live.send_tool_response(function_responses=responses)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if not stop.is_set():
            logger.exception("[octophone gemini] receive error on %s: %s", call_id, exc)
    finally:
        await flush_transcripts()


async def _run_bridge(
    peer: WebRTCCallSession,
    live: Any,
    *,
    greeting: str | None,
    video_in: bool,
    mirror_transcripts: bool,
    on_tool_call: ToolCallHandler | None,
    on_session_ready: SessionReadyHandler | None = None,
    on_transcript: TranscriptHandler | None = None,
) -> None:
    stop = asyncio.Event()
    pump_tasks: list[asyncio.Task[Any]] = []
    seen_track_ids: set[int] = set()

    def _attach_track(track: Any) -> None:
        if id(track) in seen_track_ids:
            return
        seen_track_ids.add(id(track))
        if track.kind == "audio":
            pump_tasks.append(asyncio.create_task(pump_audio_to_gemini(track, live, stop)))
        elif track.kind == "video" and video_in:
            pump_tasks.append(asyncio.create_task(pump_video_to_gemini(track, live, stop)))

    unsub_track = peer.on("track", _attach_track)
    unsub_closed = peer.on("closed", lambda *_args: stop.set())

    try:
        if peer._closed:
            return

        for existing in list(peer.tracks):
            _attach_track(existing)

        pump_tasks.append(
            asyncio.create_task(
                pump_gemini_to_octophone(
                    peer.bot,
                    peer,
                    peer.call_id,
                    live,
                    stop,
                    mirror_transcripts=mirror_transcripts,
                    on_tool_call=on_tool_call,
                    on_transcript=on_transcript,
                )
            )
        )

        if on_session_ready is not None:
            await _maybe_await(on_session_ready(live))

        if greeting:
            await live.send_realtime_input(text=greeting)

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


async def bridge_gemini_live(
    peer: WebRTCCallSession,
    *,
    live: Any = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    voice: str = "Charon",
    system_instruction: str = DEFAULT_SYSTEM_PROMPT,
    config: types.LiveConnectConfig | None = None,
    greeting: str | None = "Greet the user briefly in one short sentence and ask how you can help.",
    video_in: bool = False,
    mirror_transcripts: bool = True,
    on_tool_call: ToolCallHandler | None = None,
    on_session_ready: SessionReadyHandler | None = None,
    on_transcript: TranscriptHandler | None = None,
    leave_on_exit: bool = True,
) -> None:
    """
    Bridge a Octophone `WebRTCCallSession` directly to Gemini Live until the call ends.

    Pass an already-open `google.genai` live session via `live=...`, or omit `live`
    to connect automatically using `GOOGLE_API_KEY` / `GEMINI_API_KEY`.
    """
    try:
        await peer.bot.set_state(peer.call_id, "listening", "Gemini Live · WebRTC")

        if live is not None:
            await _run_bridge(
                peer,
                live,
                greeting=greeting,
                video_in=video_in,
                mirror_transcripts=mirror_transcripts,
                on_tool_call=on_tool_call,
                on_session_ready=on_session_ready,
                on_transcript=on_transcript,
            )
        else:
            key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) in your environment.")
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            live_config = config or build_live_config(
                voice=voice,
                system_instruction=system_instruction,
            )
            async with client.aio.live.connect(model=model, config=live_config) as session:
                await _run_bridge(
                    peer,
                    session,
                    greeting=greeting,
                    video_in=video_in,
                    mirror_transcripts=mirror_transcripts,
                    on_tool_call=on_tool_call,
                    on_session_ready=on_session_ready,
                    on_transcript=on_transcript,
                )
    finally:
        if leave_on_exit:
            await peer.leave()


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_SYSTEM_PROMPT",
    "bridge_gemini_live",
    "build_live_config",
    "inject_gemini_context",
    "pump_audio_to_gemini",
    "pump_gemini_to_octophone",
    "pump_video_to_gemini",
]
