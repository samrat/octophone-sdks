"""
Minimal drop-in LiveKit Agents audio/video I/O adapter for Octophone.

Attach `OctophoneIO` to any LiveKit `AgentSession` and talk to your agent straight
from your iPhone (native CallKit + 48 kHz Opus WebRTC) — with zero LiveKit server
required for local dev and zero STT/TTS in Octophone.

    from livekit.agents import Agent, AgentSession
    from livekit.plugins.google.realtime import RealtimeModel
    from octophone.livekit import OctophoneIO

    io = OctophoneIO(token=os.environ["OCTOPHONE_TOKEN"])
    session = AgentSession(llm=RealtimeModel(voice="Charon"))
    io.attach(session)

    await io.ring(reason="Staging canary passed. Promote?")
    await io.wait_for_call()
    await session.start(agent=Agent(instructions="Be concise."))

Requires: `pip install livekit-agents aiortc av numpy websockets`
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

import av
import numpy as np
from livekit import rtc
from livekit.agents.voice import io as lk_io

from octophone import Octophone
from octophone.webrtc import PCMOutputAudioTrack, WebRTCCallSession

logger = logging.getLogger(__name__)

CallbackFn = Callable[..., Awaitable[None] | None]


async def _maybe_await(result: Any) -> None:
    if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
        await result


class OctophoneAudioInput(lk_io.AudioInput):
    """LiveKit `AudioInput` fed by a remote `aiortc` Opus WebRTC audio track."""

    def __init__(self, sample_rate: int = 16_000, num_channels: int = 1) -> None:
        super().__init__(label="OctophoneAudioInput")
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._queue: asyncio.Queue[rtc.AudioFrame | None] = asyncio.Queue(maxsize=100)
        self._reader_task: asyncio.Task[Any] | None = None
        self._closed = False

    def attach_track(self, track: Any) -> None:
        if self._closed:
            return
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
        self._reader_task = asyncio.create_task(self._read_loop(track))

    async def _read_loop(self, track: Any) -> None:
        layout = "mono" if self._num_channels == 1 else "stereo"
        resampler = av.AudioResampler(format="s16", layout=layout, rate=self._sample_rate)

        try:
            while not self._closed:
                av_frame = await track.recv()
                for resampled in resampler.resample(av_frame):
                    # Use to_ndarray().tobytes() to avoid FFmpeg plane alignment padding bytes.
                    pcm = resampled.to_ndarray().astype(np.int16, copy=False).tobytes()
                    if not pcm:
                        continue
                    samples_per_ch = len(pcm) // (2 * self._num_channels)
                    if samples_per_ch <= 0:
                        continue
                    lk_frame = rtc.AudioFrame(
                        data=pcm,
                        sample_rate=self._sample_rate,
                        num_channels=self._num_channels,
                        samples_per_channel=samples_per_ch,
                    )
                    if self._queue.full():
                        try:
                            self._queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    self._queue.put_nowait(lk_frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("[octophone livekit] audio input reader stopped: %s", exc)

    async def __anext__(self) -> rtc.AudioFrame:
        frame = await self._queue.get()
        if frame is None:
            raise StopAsyncIteration
        return frame

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
        self._reader_task = None
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._queue.put_nowait(None)


class OctophoneVideoInput(lk_io.VideoInput):
    """Optional LiveKit `VideoInput` fed by a remote `aiortc` iPhone camera track."""

    def __init__(self, fps: float = 1.0) -> None:
        super().__init__(label="OctophoneVideoInput")
        self._fps = max(0.1, fps)
        self._queue: asyncio.Queue[rtc.VideoFrame | None] = asyncio.Queue(maxsize=4)
        self._reader_task: asyncio.Task[Any] | None = None
        self._closed = False

    def attach_track(self, track: Any) -> None:
        if self._closed:
            return
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
        self._reader_task = asyncio.create_task(self._read_loop(track))

    async def _read_loop(self, track: Any) -> None:
        min_interval = 1.0 / self._fps
        last_pushed = 0.0
        loop = asyncio.get_running_loop()

        try:
            while not self._closed:
                av_frame = await track.recv()
                now = loop.time()
                if now - last_pushed < min_interval:
                    continue
                last_pushed = now

                rgb = av_frame.to_rgb()
                data = rgb.to_ndarray().tobytes()
                lk_frame = rtc.VideoFrame(
                    width=rgb.width,
                    height=rgb.height,
                    type=rtc.VideoBufferType.RGB24,
                    data=data,
                )
                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                self._queue.put_nowait(lk_frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("[octophone livekit] video input reader stopped: %s", exc)

    async def __anext__(self) -> rtc.VideoFrame:
        frame = await self._queue.get()
        if frame is None:
            raise StopAsyncIteration
        return frame

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
        self._reader_task = None
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._queue.put_nowait(None)


class OctophoneAudioOutput(lk_io.AudioOutput):
    """LiveKit `AudioOutput` streaming into Octophone's 48 kHz Opus `PCMOutputAudioTrack`."""

    def __init__(
        self,
        track_getter: Callable[[], PCMOutputAudioTrack],
        *,
        sample_rate: int = 24_000,
    ) -> None:
        super().__init__(
            label="OctophoneAudioOutput",
            capabilities=lk_io.AudioOutputCapabilities(pause=False),
            sample_rate=sample_rate,
        )
        self._track_getter = track_getter
        self._segment_started = False
        self._pushed_duration = 0.0
        self._interrupted_event = asyncio.Event()
        self._flush_task: asyncio.Task[Any] | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            await self._flush_task

        await super().capture_frame(frame)
        if not self._segment_started:
            self._segment_started = True
            self._pushed_duration = 0.0
            self._interrupted_event.clear()
            self.on_playback_started(created_at=time.time())

        self._pushed_duration += frame.duration
        track = self._track_getter()
        await track.write_pcm_async(
            bytes(frame.data),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
        )

    def flush(self) -> None:
        super().flush()
        if not self._segment_started:
            return
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
        self._flush_task = asyncio.create_task(self._wait_for_playout())

    def clear_buffer(self) -> None:
        self._track_getter().clear()
        if self._segment_started:
            self._interrupted_event.set()
            if self._flush_task is None or self._flush_task.done():
                played = self._pushed_duration
                self._segment_started = False
                self._pushed_duration = 0.0
                self.on_playback_finished(playback_position=played, interrupted=True)

    async def _wait_for_playout(self) -> None:
        track = self._track_getter()
        try:
            while track.buffered_ms > 0 and not self._interrupted_event.is_set():
                if track.readyState != "live":
                    break
                await asyncio.sleep(0.015)

            interrupted = self._interrupted_event.is_set()
            remaining_s = track.buffered_ms / 1000.0 if interrupted else 0.0
            played = max(0.0, self._pushed_duration - remaining_s)
            if interrupted:
                track.clear()

            self._segment_started = False
            self._pushed_duration = 0.0
            self._interrupted_event.clear()
            self.on_playback_finished(playback_position=played, interrupted=interrupted)
        except asyncio.CancelledError:
            self._segment_started = False
            self._pushed_duration = 0.0
            self._interrupted_event.clear()

    async def aclose(self) -> None:
        self.clear_buffer()
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
            try:
                await self._flush_task
            except (asyncio.CancelledError, Exception):
                pass
        self._flush_task = None


class OctophoneIO:
    """
    Minimal drop-in audio/video I/O adapter connecting a LiveKit `AgentSession`
    straight to your iPhone (CallKit) or browser over Octophone's Direct WebRTC SFU.
    """

    def __init__(
        self,
        token: str | None = None,
        *,
        url: str | None = None,
        bot: Octophone | None = None,
        call_id: str | None = None,
        in_rate: int = 16_000,
        out_rate: int = 24_000,
        video_in: bool = False,
        video_in_fps: float = 1.0,
        mirror_transcripts: bool = True,
        connect_timeout: float = 15.0,
    ) -> None:
        self._owns_bot = bot is None
        self._call_id = call_id
        self._in_rate = in_rate
        self._out_rate = out_rate
        self._video_in_enabled = video_in
        self._mirror_transcripts = mirror_transcripts
        self._connect_timeout = connect_timeout

        if bot is not None:
            self._bot = bot
        else:
            caps = {
                "mode": "realtime",
                "audio": True,
                "video": video_in,
            }
            self._bot = Octophone(token, url=url, capabilities=caps)

        self._audio_track = PCMOutputAudioTrack()
        self._audio_input = OctophoneAudioInput(sample_rate=in_rate)
        self._audio_output = OctophoneAudioOutput(
            lambda: self._audio_track,
            sample_rate=out_rate,
        )
        self._video_input = OctophoneVideoInput(fps=video_in_fps) if video_in else None

        self._session: WebRTCCallSession | None = None
        self._agent_session: Any = None
        self._join_lock = asyncio.Lock()
        self._call_connected_event = asyncio.Event()
        self._call_ended_event = asyncio.Event()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._on_connected_cbs: list[CallbackFn] = []
        self._on_disconnected_cbs: list[CallbackFn] = []
        self._closed = False

        if self._owns_bot:
            self._bot.on_call_started(self._handle_call_started)
            self._bot.on_call_ended(self._handle_call_ended)

    @property
    def bot(self) -> Octophone:
        """Underlying `Octophone` client for optional low-level access."""
        return self._bot

    @property
    def call_id(self) -> str | None:
        return self._call_id

    @property
    def audio_input(self) -> OctophoneAudioInput:
        return self._audio_input

    @property
    def audio_output(self) -> OctophoneAudioOutput:
        return self._audio_output

    @property
    def video_input(self) -> OctophoneVideoInput | None:
        return self._video_input

    @property
    def audio_track(self) -> PCMOutputAudioTrack:
        return self._audio_track

    @property
    def webrtc_session(self) -> WebRTCCallSession | None:
        return self._session

    def on_connected(self, fn: CallbackFn) -> CallbackFn:
        self._on_connected_cbs.append(fn)
        return fn

    def on_disconnected(self, fn: CallbackFn) -> CallbackFn:
        self._on_disconnected_cbs.append(fn)
        return fn

    def attach(self, session: Any) -> OctophoneIO:
        """Wire this `OctophoneIO` into a LiveKit `AgentSession`'s audio/video I/O."""
        self._agent_session = session
        session.input.audio = self._audio_input
        session.output.audio = self._audio_output
        if self._video_input is not None:
            session.input.video = self._video_input

        @session.on("agent_state_changed")
        def _on_agent_state(ev: Any) -> None:
            new_state = getattr(ev, "new_state", None)
            if new_state in ("listening", "thinking", "speaking"):
                label = str(new_state).capitalize()
                self._schedule(self._set_bot_state(str(new_state), label))

        if self._mirror_transcripts:
            @session.on("user_input_transcribed")
            def _on_user_transcript(ev: Any) -> None:
                if getattr(ev, "is_final", False):
                    text = (getattr(ev, "transcript", "") or "").strip()
                    if text:
                        self._schedule(self._send_transcript(text, role="user"))

            @session.on("conversation_item_added")
            def _on_item_added(ev: Any) -> None:
                item = getattr(ev, "item", None)
                if item is None or getattr(item, "role", None) != "assistant":
                    return
                text_fn = getattr(item, "text_content", None)
                text = text_fn if isinstance(text_fn, str) else ""
                text = text.strip()
                if text:
                    self._schedule(self._send_transcript(text, role="bot"))

        return self

    async def connect(self, timeout: float = 15.0) -> dict[str, Any]:
        """Connect outbound to Octophone `/bot/v1` and await `hello`."""
        if not self._bot.connected:
            return await self._bot.connect(timeout=timeout)
        return self._bot.bot_info or {}

    async def ring(self, reason: str | None = None) -> dict[str, Any]:
        """Ring your iPhone (CallKit) / browser and return `call.ringing` metadata."""
        await self.connect()
        return await self._bot.ring(reason=reason, kind="conversation")

    async def join(self, call_id: str | None = None) -> WebRTCCallSession:
        """Join an already-started Octophone call as a Direct WebRTC peer."""
        target_call_id = call_id or self._call_id
        if not target_call_id:
            raise ValueError("call_id is required to join a call directly")
        await self.connect(timeout=self._connect_timeout)
        await self._join_call({"call_id": target_call_id, "mode": "realtime"})
        assert self._session is not None
        return self._session

    async def wait_for_call(self, timeout: float | None = None) -> str:
        """Wait until a call is answered/connected over WebRTC and return its `call_id`."""
        await self.connect(timeout=self._connect_timeout)
        if self._call_id is not None and self._session is None:
            await self.join(self._call_id)
        if timeout is not None:
            await asyncio.wait_for(self._call_connected_event.wait(), timeout=timeout)
        else:
            await self._call_connected_event.wait()
        assert self._call_id is not None
        return self._call_id

    async def wait_for_disconnect(self) -> None:
        await self._call_ended_event.wait()

    async def end_call(self, reason: str = "normal") -> dict[str, Any] | None:
        if not self._call_id or not self._bot.connected:
            return None
        return await self._bot.end_call(self._call_id, reason=reason)

    async def dispatch_call_ended(self, event: dict[str, Any]) -> None:
        """Notify a per-call `OctophoneIO` when a shared `Octophone` host receives `call.ended`."""
        await self._handle_call_ended(event)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._call_ended_event.set()

        await self._audio_input.aclose()
        if self._video_input is not None:
            await self._video_input.aclose()
        await self._audio_output.aclose()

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
            self._audio_track = PCMOutputAudioTrack()

            session = WebRTCCallSession(
                self._bot,
                call_id,
                connect_timeout=self._connect_timeout,
            )
            session.on("track", self._handle_remote_track)
            session.on("closed", self._on_session_closed)

            self._session = session
            await session.join(audio_track=self._audio_track)
            await self._set_bot_state("listening", "Live WebRTC")
            self._call_connected_event.set()

        for cb in list(self._on_connected_cbs):
            await _maybe_await(cb(event))

    def _handle_remote_track(self, track: Any) -> None:
        if track.kind == "audio":
            self._audio_input.attach_track(track)
        elif track.kind == "video" and self._video_input is not None:
            self._video_input.attach_track(track)

    async def _handle_call_ended(self, event: dict[str, Any]) -> None:
        call_id = event.get("call_id")
        if self._call_id and call_id and call_id != self._call_id:
            return

        session = self._session
        self._session = None
        if session is not None:
            await session.leave(notify_server=False, reason=event.get("reason", "ended"))

        self._call_ended_event.set()
        for cb in list(self._on_disconnected_cbs):
            await _maybe_await(cb(event))

    async def _on_session_closed(self, call_id: str, reason: str) -> None:
        if self._session is not None and self._session.call_id == call_id:
            self._session = None
            self._call_ended_event.set()
            for cb in list(self._on_disconnected_cbs):
                await _maybe_await(cb({"call_id": call_id, "reason": reason}))

    async def _send_transcript(self, text: str, *, role: str) -> None:
        if self._call_id and self._bot.connected:
            await self._bot.send_transcript(self._call_id, text, role=role, final=True)

    async def _set_bot_state(self, state: str, label: str | None = None) -> None:
        if self._call_id and self._bot.connected:
            await self._bot.set_state(self._call_id, state, label=label)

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
            logger.debug("[octophone livekit] background task error: %s", exc)


__all__ = [
    "OctophoneAudioInput",
    "OctophoneAudioOutput",
    "OctophoneIO",
    "OctophoneVideoInput",
]
