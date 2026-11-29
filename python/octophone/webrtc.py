"""
Direct WebRTC peer session (`aiortc`) for Octophone `/bot/v1` audio-in / audio-out bots.

Joins Octophone's Octoroom SFU (Cloudflare Realtime SFU or local `Octoroom.Cloudflare.Local`)
directly as a 48 kHz Opus WebRTC peer with zero server-side STT/TTS transcoding.

Requires: `pip install aiortc av numpy`
"""

from __future__ import annotations

import asyncio
import logging
from fractions import Fraction
from typing import Any, Awaitable, Callable

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)

logger = logging.getLogger(__name__)

WEBRTC_AUDIO_SAMPLE_RATE = 48_000
WEBRTC_AUDIO_CHANNELS = 1
WEBRTC_PTIME = 0.020  # 20 ms Opus frame
WEBRTC_SAMPLES_PER_FRAME = int(WEBRTC_AUDIO_SAMPLE_RATE * WEBRTC_PTIME)  # 960
WEBRTC_BYTES_PER_FRAME = WEBRTC_SAMPLES_PER_FRAME * 2 * WEBRTC_AUDIO_CHANNELS  # 1920 bytes


async def _maybe_await(result: Any) -> None:
    if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
        await result


class PCMOutputAudioTrack(MediaStreamTrack):
    """
    `aiortc` outgoing audio track backed by a low-latency PCM16 jitter buffer.

    Accepts arbitrary PCM16 input chunks (e.g. 16 kHz / 24 kHz mono or stereo from
    TTS, Gemini Live, or OpenAI Realtime), resamples to 48 kHz mono `s16` for Opus
    encoding, paces frames at real-time 20 ms intervals, and emits silence when idle.

    Call `clear()` on barge-in to immediately flush buffered audio.
    """

    kind = "audio"

    def __init__(
        self,
        sample_rate: int = WEBRTC_AUDIO_SAMPLE_RATE,
        *,
        prebuffer_ms: float = 40.0,
        target_buffer_ms: float = 80.0,
    ) -> None:
        super().__init__()
        self._sample_rate = sample_rate
        self._samples_per_frame = int(sample_rate * WEBRTC_PTIME)
        self._bytes_per_frame = self._samples_per_frame * 2
        self._time_base = Fraction(1, sample_rate)

        self._prebuffer_bytes = max(
            self._bytes_per_frame,
            int((prebuffer_ms / 1000.0) * sample_rate) * 2,
        )
        self._target_buffer_bytes = max(
            self._prebuffer_bytes,
            int((target_buffer_ms / 1000.0) * sample_rate) * 2,
        )

        self._buffer = bytearray()
        self._resamplers: dict[tuple[int, int], av.AudioResampler] = {}
        self._start_time: float | None = None
        self._timestamp = 0
        self._playing = False
        self._idle_ticks_with_tail = 0
        self._drain_event = asyncio.Event()
        self._drain_event.set()
        self._silence = np.zeros((1, self._samples_per_frame), dtype=np.int16)

    def write_pcm(self, pcm_bytes: bytes, sample_rate: int, num_channels: int = 1) -> None:
        """Append raw signed 16-bit little-endian PCM bytes to the outgoing playout buffer."""
        if not pcm_bytes:
            return

        if sample_rate == self._sample_rate and num_channels == 1:
            self._buffer.extend(pcm_bytes)
        else:
            key = (sample_rate, num_channels)
            resampler = self._resamplers.get(key)
            if resampler is None:
                resampler = av.AudioResampler(
                    format="s16",
                    layout="mono",
                    rate=self._sample_rate,
                )
                self._resamplers[key] = resampler

            sample_count = len(pcm_bytes) // (2 * num_channels)
            if sample_count <= 0:
                return

            trimmed = pcm_bytes[: sample_count * 2 * num_channels]
            layout = "mono" if num_channels == 1 else "stereo"
            # PyAV packed s16 expects shape (1, samples * channels)
            arr = np.frombuffer(trimmed, dtype=np.int16).reshape(1, sample_count * num_channels)
            in_frame = av.AudioFrame.from_ndarray(arr, format="s16", layout=layout)
            in_frame.sample_rate = sample_rate

            for out_frame in resampler.resample(in_frame):
                # IMPORTANT: use `to_ndarray().tobytes()`, NOT `bytes(out_frame.planes[0])`,
                # because FFmpeg/PyAV planes include SIMD line-size alignment padding bytes.
                out_bytes = out_frame.to_ndarray().astype(np.int16, copy=False).tobytes()
                if out_bytes:
                    self._buffer.extend(out_bytes)

        self._idle_ticks_with_tail = 0
        if len(self._buffer) >= self._target_buffer_bytes:
            self._drain_event.clear()

    async def write_pcm_async(
        self, pcm_bytes: bytes, sample_rate: int, num_channels: int = 1
    ) -> bool:
        """Append PCM and apply bounded real-time backpressure so playout stays smooth."""
        if self.readyState != "live":
            return False
        self.write_pcm(pcm_bytes, sample_rate=sample_rate, num_channels=num_channels)
        while len(self._buffer) >= self._target_buffer_bytes and self.readyState == "live":
            await self._drain_event.wait()
        return self.readyState == "live"

    def clear(self) -> None:
        """Immediately flush queued audio (e.g. on user barge-in)."""
        self._buffer.clear()
        self._playing = False
        self._idle_ticks_with_tail = 0
        self._resamplers.clear()
        self._drain_event.set()

    def stop(self) -> None:
        self._buffer.clear()
        self._playing = False
        self._drain_event.set()
        super().stop()

    @property
    def buffered_ms(self) -> float:
        return (len(self._buffer) / (2.0 * self._sample_rate)) * 1000.0

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError("Track ended")

        loop = asyncio.get_running_loop()
        now = loop.time()

        if self._start_time is None:
            self._start_time = now
            self._timestamp = 0
        else:
            self._timestamp += self._samples_per_frame
            target = self._start_time + (self._timestamp / self._sample_rate)
            wait = target - now
            if wait > 0:
                await asyncio.sleep(wait)
            elif wait < -0.25:
                # Re-sync wall clock after long event-loop stalls so we don't burst frames
                self._start_time = loop.time() - (self._timestamp / self._sample_rate)

        # Wait for a short jitter cushion when starting from silence so early chunks don't stutter.
        if not self._playing and len(self._buffer) >= self._prebuffer_bytes:
            self._playing = True

        if self._playing and len(self._buffer) >= self._bytes_per_frame:
            chunk = bytes(self._buffer[: self._bytes_per_frame])
            del self._buffer[: self._bytes_per_frame]
            self._idle_ticks_with_tail = 0
            arr = np.frombuffer(chunk, dtype=np.int16).reshape(1, self._samples_per_frame)
        elif self._buffer:
            self._idle_ticks_with_tail += 1
            if len(self._buffer) >= self._bytes_per_frame and self._idle_ticks_with_tail >= 2:
                # Pre-buffer timed out with >= 1 full frame ready; start playing immediately.
                self._playing = True
                chunk = bytes(self._buffer[: self._bytes_per_frame])
                del self._buffer[: self._bytes_per_frame]
                self._idle_ticks_with_tail = 0
                arr = np.frombuffer(chunk, dtype=np.int16).reshape(1, self._samples_per_frame)
            elif len(self._buffer) < self._bytes_per_frame and self._idle_ticks_with_tail >= 2:
                # End of burst: flush final partial tail padded cleanly to 20 ms.
                chunk = bytes(self._buffer) + b"\x00" * (
                    self._bytes_per_frame - len(self._buffer)
                )
                self._buffer.clear()
                self._playing = False
                self._idle_ticks_with_tail = 0
                arr = np.frombuffer(chunk, dtype=np.int16).reshape(1, self._samples_per_frame)
            else:
                arr = self._silence
        else:
            self._playing = False
            self._idle_ticks_with_tail = 0
            arr = self._silence

        if len(self._buffer) < self._target_buffer_bytes:
            self._drain_event.set()

        frame = av.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
        frame.sample_rate = self._sample_rate
        frame.pts = self._timestamp
        frame.time_base = self._time_base
        return frame


class MediaStreamError(Exception):
    """Raised when `recv()` is called on an ended `PCMOutputAudioTrack`."""


class WebRTCCallSession:
    """
    Manages a single Direct WebRTC peer connection to Octophone's Octoroom SFU
    over the bot's `/bot/v1` WebSocket connection.
    """

    def __init__(
        self,
        bot: Any,
        call_id: str,
        *,
        publish: list[str] | None = None,
        connect_timeout: float = 15.0,
    ) -> None:
        self.bot = bot
        self.call_id = call_id
        self.publish_sources = publish
        self.connect_timeout = connect_timeout

        self.pc: RTCPeerConnection | None = None
        self.participant_id: str | None = None
        self.ice_servers: list[dict[str, Any]] = []
        self.participants: list[dict[str, Any]] = []
        self.remote_tracks: dict[str, dict[str, Any]] = {}
        self.tracks: list[MediaStreamTrack] = []
        self.audio_track: PCMOutputAudioTrack | None = None

        self._signal_lock = asyncio.Lock()
        self._closed = False
        self._listeners: dict[str, list[Callable[..., Any]]] = {}

    def on(self, event: str, fn: Callable[..., Any]) -> Callable[[], None]:
        self._listeners.setdefault(event, []).append(fn)

        def _unsub() -> None:
            lst = self._listeners.get(event)
            if lst and fn in lst:
                lst.remove(fn)

        return _unsub

    def _emit(self, event: str, *args: Any) -> None:
        for fn in list(self._listeners.get(event, [])):
            try:
                res = fn(*args)
                if asyncio.iscoroutine(res) or isinstance(res, asyncio.Future):
                    asyncio.create_task(res)
            except Exception:
                logger.exception("[octophone webrtc] listener error on %s", event)

    async def join(
        self,
        *,
        audio_track: MediaStreamTrack | None = None,
        video_track: MediaStreamTrack | None = None,
    ) -> WebRTCCallSession:
        """Join the call room, publish tracks, complete SDP/ICE handshake, and notify SFU."""
        self.bot._register_webrtc_session(self.call_id, self)

        try:
            joined = await self.bot.webrtc_join(self.call_id, publish=self.publish_sources)
            self.participant_id = joined.get("participant_id")
            self.ice_servers = joined.get("ice_servers") or []
            self.participants = joined.get("participants") or []
            self._emit("participants", self.participants)

            # Cloudflare Realtime SFU is ICE-lite: it learns the bot's public
            # address from incoming UDP connectivity checks (peer-reflexive), so
            # STUN (`srflx`) gathering isn't needed and causes `aioice` to block
            # ~5s per unreachable/VPN interface waiting for STUN timeouts. Keep
            # only TURN relay servers if configured.
            rtc_servers = []
            for entry in self.ice_servers:
                raw_urls = entry.get("urls")
                if not raw_urls:
                    continue
                url_list = [raw_urls] if isinstance(raw_urls, str) else list(raw_urls)
                turn_urls = [
                    u for u in url_list if isinstance(u, str) and u.lower().startswith(("turn:", "turns:"))
                ]
                if not turn_urls:
                    continue
                rtc_servers.append(
                    RTCIceServer(
                        urls=turn_urls if len(turn_urls) > 1 else turn_urls[0],
                        username=entry.get("username"),
                        credential=entry.get("credential"),
                    )
                )

            pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=rtc_servers))
            self.pc = pc

            connected_event = asyncio.Event()
            failed_event = asyncio.Event()

            @pc.on("connectionstatechange")
            def _on_conn_state() -> None:
                if self.pc is not pc:
                    return
                state = pc.connectionState
                self._emit("connection", state)
                if state == "connected":
                    connected_event.set()
                elif state in ("failed", "closed"):
                    failed_event.set()

            @pc.on("track")
            def _on_track(track: MediaStreamTrack) -> None:
                self.tracks.append(track)
                self._emit("track", track)

            if audio_track is None:
                audio_track = PCMOutputAudioTrack()
            if isinstance(audio_track, PCMOutputAudioTrack):
                self.audio_track = audio_track

            audio_tr = pc.addTransceiver(audio_track, direction="sendonly")
            video_tr = (
                pc.addTransceiver(video_track, direction="sendonly")
                if video_track is not None
                else None
            )

            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)

            mids: dict[str, str] = {"mic": str(audio_tr.mid)}
            if video_tr is not None and video_tr.mid is not None:
                mids["camera"] = str(video_tr.mid)

            published = await self.bot.webrtc_publish(
                self.call_id,
                pc.localDescription.sdp,
                mids,
            )

            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=published["sdp"], type="answer")
            )

            if pc.connectionState != "connected":
                conn_wait = asyncio.create_task(connected_event.wait())
                fail_wait = asyncio.create_task(failed_event.wait())
                try:
                    done, pending = await asyncio.wait(
                        {conn_wait, fail_wait},
                        timeout=self.connect_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if not done:
                        raise TimeoutError("WebRTC ICE/DTLS connect timeout")
                    if failed_event.is_set() and not connected_event.is_set():
                        raise RuntimeError(f"PeerConnection entered {pc.connectionState}")
                finally:
                    conn_wait.cancel()
                    fail_wait.cancel()

            await self.bot.webrtc_connected(self.call_id)
            self._emit("connected", self.participant_id)
            return self
        except Exception:
            await self.leave(notify_server=False)
            raise

    async def leave(self, *, notify_server: bool = True, reason: str = "left") -> None:
        if self._closed:
            return
        self._closed = True
        self.bot._unregister_webrtc_session(self.call_id, self)

        if notify_server:
            try:
                await self.bot.webrtc_leave(self.call_id)
            except Exception:
                pass

        if self.audio_track is not None:
            self.audio_track.clear()
            self.audio_track.stop()

        pc = self.pc
        self.pc = None
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                pass

        self._emit("closed", self.call_id, reason)

    async def _handle_signal(self, msg: dict[str, Any]) -> None:
        if self._closed:
            return

        kind = msg.get("type")

        if kind == "webrtc.renegotiate":
            async with self._signal_lock:
                if self._closed or self.pc is None:
                    return
                try:
                    await self.pc.setRemoteDescription(
                        RTCSessionDescription(sdp=msg["sdp"], type="offer")
                    )
                    answer = await self.pc.createAnswer()
                    await self.pc.setLocalDescription(answer)
                    await self.bot.webrtc_answer(
                        self.call_id,
                        msg["op_id"],
                        self.pc.localDescription.sdp,
                    )
                except Exception as exc:
                    if not self._closed and not isinstance(exc, (ConnectionError, asyncio.CancelledError)):
                        logger.exception("[octophone webrtc] renegotiate failed: %s", exc)
                        self._emit("error", exc)
            return

        if kind == "webrtc.close":
            async with self._signal_lock:
                if self._closed or self.pc is None:
                    return
                try:
                    mids = set(msg.get("mids") or [])
                    for tr in self.pc.getTransceivers():
                        if tr.mid in mids:
                            await tr.stop()
                    offer = await self.pc.createOffer()
                    await self.pc.setLocalDescription(offer)
                    resp = await self.bot.webrtc_close_offer(
                        self.call_id,
                        msg["op_id"],
                        self.pc.localDescription.sdp,
                    )
                    await self.pc.setRemoteDescription(
                        RTCSessionDescription(sdp=resp["sdp"], type="answer")
                    )
                except Exception as exc:
                    if not self._closed and not isinstance(exc, (ConnectionError, asyncio.CancelledError)):
                        logger.exception("[octophone webrtc] close_offer failed: %s", exc)
                        self._emit("error", exc)
            return

        if kind == "webrtc.tracks":
            if msg.get("reset"):
                self.remote_tracks.clear()
            for mid in msg.get("removed") or []:
                self.remote_tracks.pop(mid, None)
            for info in msg.get("added") or []:
                mid = info.get("mid")
                if mid is not None:
                    self.remote_tracks[mid] = info
            self._emit("tracks", msg)
            return

        if kind == "webrtc.room_event":
            participant = msg.get("participant")
            ev = msg.get("event")
            if ev == "joined" and participant:
                self.participants = [
                    p for p in self.participants if p.get("id") != participant.get("id")
                ] + [participant]
            elif ev == "left" and participant:
                self.participants = [
                    p for p in self.participants if p.get("id") != participant.get("id")
                ]
            elif participant:
                self.participants = [
                    participant if p.get("id") == participant.get("id") else p
                    for p in self.participants
                ]
            self._emit("room_event", msg)
            self._emit("participants", self.participants)
            return

        if kind in ("webrtc.closed", "webrtc.kicked"):
            reason = msg.get("reason") or "closed"
            await self.leave(notify_server=False, reason=reason)


__all__ = [
    "MediaStreamError",
    "PCMOutputAudioTrack",
    "WEBRTC_AUDIO_SAMPLE_RATE",
    "WebRTCCallSession",
]
