"""
Minimal drop-in Pipecat transport for Octophone.

Swap out `SmallWebRTCTransport` / `DailyTransport` for `OctophoneTransport` and talk
to your Pipecat pipeline on your iPhone—
with zero changes to your pipeline, prompts, or tools.

Requires: `pip install pipecat-ai aiortc av numpy websockets`
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import inspect
import logging
import sys
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import av
import numpy as np
from pipecat.frames import frames as pipecat_frames
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputImageRawFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

from octophone import Octophone
from octophone.webrtc import PCMOutputAudioTrack, WebRTCCallSession

logger = logging.getLogger(__name__)

# Support both newer (`InterruptionFrame`) and older (`StartInterruptionFrame`) Pipecat versions.
_INTERRUPTION_CLASSES: tuple[type, ...] = tuple(
    cls
    for name in ("InterruptionFrame", "StartInterruptionFrame")
    if (cls := getattr(pipecat_frames, name, None)) is not None
)


class OctophoneParams(TransportParams):
    """Transport parameters for `OctophoneTransport` / `OctophoneWebRTCTransport`."""

    audio_in_enabled: bool = True
    audio_out_enabled: bool = True
    audio_in_channels: int = 1
    audio_out_channels: int = 1
    video_in_fps: float = 1.0
    mirror_transcripts: bool = True
    connect_timeout: float = 15.0


@dataclass
class OctophoneRunnerArguments:
    """Runner arguments passed to `async def bot(runner_args)` by `octophone.pipecat.main()`."""

    bot: Octophone
    call_id: str
    event: dict[str, Any] = field(default_factory=dict)
    handle_sigint: bool = False
    body: dict[str, Any] = field(default_factory=dict)
    cli_args: argparse.Namespace | None = None
    _transports: list[OctophoneWebRTCTransport] = field(
        default_factory=list, repr=False, compare=False
    )

    def _register_transport(self, transport: OctophoneWebRTCTransport) -> None:
        if transport not in self._transports:
            self._transports.append(transport)


_current_runner_args: contextvars.ContextVar[OctophoneRunnerArguments | None] = (
    contextvars.ContextVar("octophone_pipecat_runner_args", default=None)
)


class OctophoneInputTransport(BaseInputTransport):
    """Receives remote 48 kHz Opus audio (and optional video) from Octophone's SFU."""

    def __init__(
        self,
        transport: OctophoneWebRTCTransport,
        params: OctophoneParams,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, **kwargs)
        self._transport = transport
        self._params: OctophoneParams = params
        self._started = False
        self._audio_reader_task: asyncio.Task[Any] | None = None
        self._video_reader_task: asyncio.Task[Any] | None = None
        self._pending_tracks: list[Any] = []

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._started = True
        await self.set_transport_ready(frame)
        await self._transport._ensure_started()

        for track in self._pending_tracks:
            self._attach_track(track)
        self._pending_tracks.clear()

    async def stop(self, frame: EndFrame) -> None:
        await self._teardown()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        await self._teardown()
        await super().cancel(frame)

    async def cleanup(self) -> None:
        await self._teardown()
        await super().cleanup()

    async def _teardown(self) -> None:
        self._started = False
        await self._cancel_readers()
        await self._transport._teardown_call()

    async def notify_client_connected(self) -> None:
        if self._started:
            await self.push_frame(ClientConnectedFrame())

    def handle_remote_track(self, track: Any) -> None:
        if not self._started:
            self._pending_tracks.append(track)
            return
        self._attach_track(track)

    def _attach_track(self, track: Any) -> None:
        if track.kind == "audio" and self._params.audio_in_enabled:
            old = self._audio_reader_task
            if old is not None and not old.done():
                old.cancel()
            self._audio_reader_task = self.create_task(self._read_audio_track(track))
        elif track.kind == "video" and getattr(self._params, "video_in_enabled", False):
            old = self._video_reader_task
            if old is not None and not old.done():
                old.cancel()
            self._video_reader_task = self.create_task(self._read_video_track(track))

    async def _cancel_readers(self) -> None:
        for task_attr in ("_audio_reader_task", "_video_reader_task"):
            task = getattr(self, task_attr, None)
            setattr(self, task_attr, None)
            if task is not None:
                await self.cancel_task(task)

    async def _read_audio_track(self, track: Any) -> None:
        target_rate = self.sample_rate or self._params.audio_in_sample_rate or 16_000
        target_channels = self._params.audio_in_channels or 1
        layout = "mono" if target_channels == 1 else "stereo"
        resampler = av.AudioResampler(format="s16", layout=layout, rate=target_rate)

        try:
            while True:
                av_frame = await track.recv()
                for resampled in resampler.resample(av_frame):
                    # Use to_ndarray().tobytes() to avoid FFmpeg plane alignment padding bytes.
                    pcm = resampled.to_ndarray().astype(np.int16, copy=False).tobytes()
                    if not pcm:
                        continue
                    await self.push_audio_frame(
                        InputAudioRawFrame(
                            audio=pcm,
                            sample_rate=target_rate,
                            num_channels=target_channels,
                        )
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("[octophone pipecat] audio track reader stopped: %s", exc)

    async def _read_video_track(self, track: Any) -> None:
        min_interval = 1.0 / max(0.1, float(getattr(self._params, "video_in_fps", 1.0)))
        last_pushed = 0.0
        loop = asyncio.get_running_loop()

        try:
            while True:
                av_frame = await track.recv()
                now = loop.time()
                if now - last_pushed < min_interval:
                    continue
                last_pushed = now

                rgb_frame = av_frame.to_rgb()
                img_frame = InputImageRawFrame(
                    image=rgb_frame.to_ndarray().tobytes(),
                    size=(rgb_frame.width, rgb_frame.height),
                    format="RGB",
                )
                if hasattr(self, "push_video_frame"):
                    await self.push_video_frame(img_frame)
                else:
                    await self.push_frame(img_frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("[octophone pipecat] video track reader stopped: %s", exc)


class OctophoneOutputTransport(BaseOutputTransport):
    """Streams Pipecat `OutputAudioRawFrame`s straight to Octophone's 48 kHz Opus WebRTC track."""

    def __init__(
        self,
        transport: OctophoneWebRTCTransport,
        params: OctophoneParams,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, **kwargs)
        self._transport = transport
        self._params: OctophoneParams = params
        self._bot_tts_chunks: list[str] = []
        self._bot_llm_chunks: list[str] = []

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)
        await self._transport._ensure_started()

    async def stop(self, frame: EndFrame) -> None:
        await self._flush_bot_transcript()
        await super().stop(frame)
        await self._transport._teardown_call()

    async def cancel(self, frame: CancelFrame) -> None:
        self._transport.clear_audio_buffer()
        self._bot_tts_chunks.clear()
        self._bot_llm_chunks.clear()
        await super().cancel(frame)
        await self._transport._teardown_call()

    async def cleanup(self) -> None:
        self._transport.clear_audio_buffer()
        await super().cleanup()
        await self._transport._teardown_call()

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        track = self._transport.audio_track
        if track is None:
            return False
        return await track.write_pcm_async(
            frame.audio,
            sample_rate=frame.sample_rate or self.sample_rate or 24_000,
            num_channels=frame.num_channels or self._params.audio_out_channels or 1,
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if _INTERRUPTION_CLASSES and isinstance(frame, _INTERRUPTION_CLASSES):
            self._transport.clear_audio_buffer()
            await self._flush_bot_transcript()

        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._transport._schedule(self._transport._set_bot_state("speaking", "Speaking"))
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._flush_bot_transcript()
            self._transport._schedule(self._transport._set_bot_state("listening", "Listening"))
        elif isinstance(frame, TTSStoppedFrame):
            await self._flush_bot_transcript()
        elif self._params.mirror_transcripts:
            if isinstance(frame, TranscriptionFrame):
                text = (frame.text or "").strip()
                if text:
                    self._transport._schedule(
                        self._transport._send_transcript(text, role="user")
                    )
            elif isinstance(frame, TTSTextFrame):
                if frame.text:
                    self._bot_tts_chunks.append(frame.text)
            elif isinstance(frame, LLMTextFrame):
                if frame.text:
                    self._bot_llm_chunks.append(frame.text)

    async def _flush_bot_transcript(self) -> None:
        if not self._params.mirror_transcripts:
            self._bot_tts_chunks.clear()
            self._bot_llm_chunks.clear()
            return
        chunks = self._bot_tts_chunks if self._bot_tts_chunks else self._bot_llm_chunks
        full_text = "".join(chunks).strip()
        self._bot_tts_chunks.clear()
        self._bot_llm_chunks.clear()
        if full_text:
            self._transport._schedule(
                self._transport._send_transcript(full_text, role="bot")
            )


class OctophoneWebRTCTransport(BaseTransport):
    """
    Minimal drop-in Pipecat `BaseTransport` over Octophone's Direct WebRTC SFU.

    Standard Pipecat surface (`input()`, `output()`, `on_client_connected`,
    `on_client_disconnected`) plus `ring()` to ring your iPhone:

        transport = OctophoneTransport(token=os.environ["OCTOPHONE_TOKEN"])
        pipeline = Pipeline([transport.input(), stt, llm, tts, transport.output()])
        await transport.ring()
    """

    def __init__(
        self,
        token: str | OctophoneRunnerArguments | None = None,
        *,
        url: str | None = None,
        bot: Octophone | None = None,
        call_id: str | None = None,
        sample_rate: int | None = None,
        in_rate: int | None = None,
        out_rate: int | None = None,
        video_in: bool = False,
        mirror_transcripts: bool | None = None,
        params: OctophoneParams | TransportParams | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        runner_args: OctophoneRunnerArguments | None = None
        if isinstance(token, OctophoneRunnerArguments):
            runner_args = token
            token = None
        elif token is None and bot is None and call_id is None:
            runner_args = _current_runner_args.get()

        if runner_args is not None:
            bot = runner_args.bot
            call_id = runner_args.call_id

        if params is None:
            resolved_params = OctophoneParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=in_rate or sample_rate,
                audio_out_sample_rate=out_rate or sample_rate,
                video_in_enabled=video_in,
                mirror_transcripts=True if mirror_transcripts is None else mirror_transcripts,
            )
        elif isinstance(params, OctophoneParams):
            resolved_params = params
            if sample_rate is not None:
                resolved_params.audio_in_sample_rate = in_rate or sample_rate
                resolved_params.audio_out_sample_rate = out_rate or sample_rate
            else:
                if in_rate is not None:
                    resolved_params.audio_in_sample_rate = in_rate
                if out_rate is not None:
                    resolved_params.audio_out_sample_rate = out_rate
            if video_in:
                resolved_params.video_in_enabled = True
            if mirror_transcripts is not None:
                resolved_params.mirror_transcripts = mirror_transcripts
        else:
            data = params.model_dump() if hasattr(params, "model_dump") else dict(params.__dict__)
            if in_rate is not None or sample_rate is not None:
                data["audio_in_sample_rate"] = in_rate or sample_rate
            if out_rate is not None or sample_rate is not None:
                data["audio_out_sample_rate"] = out_rate or sample_rate
            if video_in:
                data["video_in_enabled"] = True
            if mirror_transcripts is not None:
                data["mirror_transcripts"] = mirror_transcripts
            resolved_params = OctophoneParams(**data)

        self._params: OctophoneParams = resolved_params
        self._owns_bot = bot is None
        self._call_id: str | None = call_id
        self._session: WebRTCCallSession | None = None
        self._audio_track = PCMOutputAudioTrack()
        self._started = False
        self._torn_down = False
        self._disconnected_emitted = False
        self._join_lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        if runner_args is not None:
            runner_args._register_transport(self)

        if bot is not None:
            self._bot = bot
        else:
            caps = {
                "mode": "realtime",
                "audio": True,
                "video": bool(getattr(self._params, "video_in_enabled", False)),
            }
            self._bot = Octophone(token, url=url, capabilities=caps)

        # Standard Pipecat transport lifecycle events only
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")

        self._input = OctophoneInputTransport(self, self._params)
        self._output = OctophoneOutputTransport(self, self._params)

        if self._owns_bot:
            self._bot.on_call_started(self._handle_call_started)
            self._bot.on_call_ended(self._handle_call_ended)

    def input(self) -> OctophoneInputTransport:
        return self._input

    def output(self) -> OctophoneOutputTransport:
        return self._output

    @property
    def bot(self) -> Octophone:
        """Underlying `Octophone` client for optional low-level access."""
        return self._bot

    @property
    def call_id(self) -> str | None:
        return self._call_id

    @property
    def audio_track(self) -> PCMOutputAudioTrack:
        return self._audio_track

    @property
    def session(self) -> WebRTCCallSession | None:
        return self._session

    def clear_audio_buffer(self) -> None:
        self._audio_track.clear()

    async def connect(self, timeout: float = 15.0) -> dict[str, Any]:
        """Connect outbound to Octophone `/bot/v1` and await `hello`."""
        if not self._bot.connected:
            return await self._bot.connect(timeout=timeout)
        return self._bot.bot_info or {}

    async def ring(self) -> dict[str, Any]:
        """Ring your iPhone / browser and return `call.ringing` metadata."""
        await self.connect()
        return await self._bot.ring(kind="conversation")

    async def end_call(self, reason: str = "normal") -> dict[str, Any] | None:
        if not self._call_id or not self._bot.connected:
            return None
        return await self._bot.end_call(self._call_id, reason=reason)

    async def dispatch_call_ended(self, event: dict[str, Any]) -> None:
        """Notify a per-call transport when a shared `Octophone` host receives `call.ended`."""
        await self._handle_call_ended(event)

    async def _ensure_started(self) -> None:
        if self._started:
            return
        self._started = True
        self._torn_down = False

        if not self._bot.connected:
            await self._bot.connect(timeout=self._params.connect_timeout)

        if self._call_id is not None and self._session is None:
            await self._join_call({"call_id": self._call_id, "mode": "realtime"})

    async def _handle_call_started(self, event: dict[str, Any]) -> None:
        await self._join_call(event)

    async def _join_call(self, event: dict[str, Any]) -> None:
        call_id = event.get("call_id")
        if not call_id:
            return

        async with self._join_lock:
            if self._session is not None and self._session.call_id == call_id:
                return
            if self._session is not None:
                await self._session.leave()
                self._session = None

            self._call_id = call_id
            self._disconnected_emitted = False
            self._audio_track = PCMOutputAudioTrack()

            session = WebRTCCallSession(
                self._bot,
                call_id,
                connect_timeout=self._params.connect_timeout,
            )
            session.on("track", self._input.handle_remote_track)
            session.on("closed", self._on_session_closed)

            self._session = session
            await session.join(audio_track=self._audio_track)
            await self._set_bot_state("listening", "Live WebRTC")

        await self._input.notify_client_connected()
        await self._call_event_handler("on_client_connected", event)

    async def _handle_call_ended(self, event: dict[str, Any]) -> None:
        call_id = event.get("call_id")
        if self._call_id and call_id and call_id != self._call_id:
            return

        session = self._session
        self._session = None
        if session is not None:
            await session.leave(notify_server=False, reason=event.get("reason", "ended"))

        await self._emit_disconnected(event)

    async def _on_session_closed(self, call_id: str, reason: str) -> None:
        if self._session is not None and self._session.call_id == call_id:
            self._session = None
            await self._emit_disconnected({"call_id": call_id, "reason": reason})

    async def _emit_disconnected(self, event: dict[str, Any]) -> None:
        if self._disconnected_emitted:
            return
        self._disconnected_emitted = True
        await self._call_event_handler("on_client_disconnected", event)

    async def _send_transcript(self, text: str, *, role: str) -> None:
        if self._call_id and self._bot.connected:
            await self._bot.send_transcript(self._call_id, text, role=role, final=True)

    async def _set_bot_state(self, state: str, label: str | None = None) -> None:
        if self._call_id and self._bot.connected:
            await self._bot.set_state(self._call_id, state, label=label)

    async def _teardown_call(self) -> None:
        if self._torn_down:
            return
        self._torn_down = True

        session = self._session
        self._session = None
        if session is not None:
            await session.leave()

        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
        self._bg_tasks.clear()

        if self._owns_bot:
            await self._bot.close()

    def _schedule(self, coro: Any) -> None:
        task = asyncio.create_task(self._run_bg(coro))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _run_bg(self, coro: Any) -> None:
        try:
            await coro
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("[octophone pipecat] background task error: %s", exc)


OctophoneTransport = OctophoneWebRTCTransport

BotFn = Callable[..., Awaitable[None]]


def _discover_bot_fn() -> BotFn:
    """Discover an async `bot(runner_args)` entrypoint from `__main__` (like `pipecat.runner.run.main`)."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and callable(getattr(main_mod, "bot", None)):
        return getattr(main_mod, "bot")

    try:
        import bot as bot_mod  # type: ignore[import-not-found]

        if callable(getattr(bot_mod, "bot", None)):
            return getattr(bot_mod, "bot")
    except ImportError:
        pass

    raise RuntimeError(
        "Could not find a `bot` function. Define `async def bot(runner_args): ...` "
        "in your script or pass it explicitly to `octophone.pipecat.main(bot)`."
    )


def _accepts_runner_args(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


async def run(
    bot_fn: BotFn | None = None,
    *,
    token: str | None = None,
    url: str | None = None,
    ring: bool = False,
    video: bool = False,
    cli_args: argparse.Namespace | None = None,
) -> None:
    """Connect to Octophone and invoke `bot(runner_args)` for each call.

    Mirrors `pipecat.runner.run.main()`:
      * By default, stays online and runs a fresh `bot(runner_args)` per inbound call
        when you tap **Call** in the Octophone app.
      * With `ring=True`, rings your phone immediately and exits cleanly once that call ends.
    """
    target_bot = bot_fn or _discover_bot_fn()
    caps = {"mode": "realtime", "audio": True, "video": bool(video), "cards": True}
    client = Octophone(token, url=url, capabilities=caps)

    active_calls: dict[str, OctophoneRunnerArguments] = {}
    active_tasks: dict[str, asyncio.Task[Any]] = {}
    ended_call_ids: set[str] = set()
    ring_call_id: str | None = None
    ring_done = asyncio.Event()

    def _maybe_finish_ring(call_id: str) -> None:
        if ring and ring_call_id and call_id == ring_call_id and call_id not in active_tasks:
            ring_done.set()

    @client.on_connected
    def _on_connected(info: dict[str, Any]) -> None:
        name = info.get("name") or "Bot"
        handle = info.get("handle") or ""
        handle_part = f" (@{handle})" if handle else ""
        if ring:
            print(f'Connected "{name}"{handle_part} — ringing your phone…', flush=True)
        else:
            print(
                f'Connected "{name}"{handle_part} — tap Call in Octophone to talk.',
                flush=True,
            )

    async def _run_call(call_id: str, event: dict[str, Any]) -> None:
        runner_args = OctophoneRunnerArguments(
            bot=client,
            call_id=call_id,
            event=event,
            handle_sigint=False,
            cli_args=cli_args,
        )
        active_calls[call_id] = runner_args
        ctx_token = _current_runner_args.set(runner_args)
        try:
            if _accepts_runner_args(target_bot):
                await target_bot(runner_args)
            else:
                await target_bot()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[octophone pipecat] bot() failed for call %s", call_id)
        finally:
            _current_runner_args.reset(ctx_token)
            for transport in list(runner_args._transports):
                try:
                    await transport._teardown_call()
                except Exception:
                    logger.debug("[octophone pipecat] teardown error for call %s", call_id)
            active_calls.pop(call_id, None)
            active_tasks.pop(call_id, None)
            _maybe_finish_ring(call_id)

    @client.on_call_started
    async def _on_call_started(event: dict[str, Any]) -> None:
        call_id = event.get("call_id")
        if not call_id or call_id in active_tasks:
            return
        active_tasks[call_id] = asyncio.create_task(_run_call(call_id, event))

    @client.on_call_ended
    async def _on_call_ended(event: dict[str, Any]) -> None:
        call_id = event.get("call_id")
        if not call_id:
            return
        ended_call_ids.add(call_id)
        runner_args = active_calls.get(call_id)
        if runner_args is not None:
            for transport in list(runner_args._transports):
                await transport.dispatch_call_ended(event)
        else:
            _maybe_finish_ring(call_id)

    try:
        if ring:
            await client.connect()
            ring_resp = await client.ring(kind="conversation")
            ring_call_id = ring_resp.get("call_id")
            if ring_call_id and ring_call_id in ended_call_ids and ring_call_id not in active_tasks:
                ring_done.set()

            waiters: list[asyncio.Task[Any]] = [asyncio.create_task(ring_done.wait())]
            if client._run_task is not None:
                waiters.append(client._run_task)
            done, pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                if task is not client._run_task:
                    task.cancel()
            for task in done:
                if task is client._run_task and not task.cancelled():
                    task.result()
        else:
            await client.run()
    finally:
        for task in list(active_tasks.values()):
            if not task.done():
                task.cancel()
        if active_tasks:
            await asyncio.gather(*active_tasks.values(), return_exceptions=True)
        await client.close()


def main(
    bot_fn: BotFn | None = None,
    *,
    parser: argparse.ArgumentParser | None = None,
    argv: list[str] | None = None,
) -> None:
    """Drop-in replacement for `pipecat.runner.run.main()` backed by Octophone.

    Usage:
        if __name__ == "__main__":
            from octophone.pipecat import main

            main()
    """
    arg_parser = parser or argparse.ArgumentParser(
        description="Run a Pipecat voice bot on Octophone."
    )
    arg_parser.add_argument(
        "--ring",
        action="store_true",
        help="Ring your phone immediately and exit when the call ends.",
    )
    arg_parser.add_argument(
        "--token",
        default=None,
        help="Octophone bot token (defaults to OCTOPHONE_TOKEN).",
    )
    arg_parser.add_argument(
        "--url",
        default=None,
        help="Octophone gateway URL (defaults to OCTOPHONE_URL).",
    )
    arg_parser.add_argument(
        "--video",
        action="store_true",
        help="Advertise inbound video capability.",
    )
    args = arg_parser.parse_args(argv)

    try:
        asyncio.run(
            run(
                bot_fn,
                token=args.token,
                url=args.url,
                ring=args.ring,
                video=args.video,
                cli_args=args,
            )
        )
    except KeyboardInterrupt:
        pass


__all__ = [
    "OctophoneInputTransport",
    "OctophoneOutputTransport",
    "OctophoneParams",
    "OctophoneRunnerArguments",
    "OctophoneTransport",
    "OctophoneWebRTCTransport",
    "main",
    "run",
]
