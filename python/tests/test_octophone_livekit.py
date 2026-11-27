"""
Unit + live WebRTC integration tests for Octophone LiveKit Agents I/O (`octophone.livekit`).

Run with:
  examples/livekit/.venv/bin/python -m unittest test.python.test_octophone_livekit -v
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import websockets
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from livekit import rtc

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "examples" / "livekit"))

from octophone.livekit import OctophoneAudioOutput, OctophoneIO  # noqa: E402
from octophone.webrtc import PCMOutputAudioTrack  # noqa: E402


def make_sine_pcm16(sample_rate: int, duration_s: float, freq_hz: float = 440.0) -> bytes:
    n = int(sample_rate * duration_s)
    samples = [
        int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


class SineAudioTrack(MediaStreamTrack):
    """Simulated iPhone microphone producing a 48 kHz 440 Hz tone over WebRTC."""

    kind = "audio"

    def __init__(self, sample_rate: int = 48_000, freq_hz: float = 440.0) -> None:
        super().__init__()
        self._sample_rate = sample_rate
        self._samples_per_frame = int(sample_rate * 0.020)
        self._time_base = Fraction(1, sample_rate)
        self._pts = 0
        self._start: float | None = None
        pcm = make_sine_pcm16(sample_rate, 0.020, freq_hz=freq_hz)
        self._arr = np.frombuffer(pcm, dtype=np.int16).reshape(1, self._samples_per_frame)

    async def recv(self) -> av.AudioFrame:
        loop = asyncio.get_running_loop()
        if self._start is None:
            self._start = loop.time()
            self._pts = 0
        else:
            self._pts += self._samples_per_frame
            wait = self._start + (self._pts / self._sample_rate) - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)

        frame = av.AudioFrame.from_ndarray(self._arr, format="s16", layout="mono")
        frame.sample_rate = self._sample_rate
        frame.pts = self._pts
        frame.time_base = self._time_base
        return frame


class TestOctophoneAudioOutput(unittest.IsolatedAsyncioTestCase):
    async def test_playback_events_and_barge_in_clear_buffer(self) -> None:
        track = PCMOutputAudioTrack()
        out = OctophoneAudioOutput(lambda: track, sample_rate=24_000)

        started_events: list[Any] = []
        finished_events: list[Any] = []
        out.on("playback_started", started_events.append)
        out.on("playback_finished", finished_events.append)

        pcm = make_sine_pcm16(24_000, 0.060)
        frame = rtc.AudioFrame(
            data=pcm,
            sample_rate=24_000,
            num_channels=1,
            samples_per_channel=len(pcm) // 2,
        )
        await out.capture_frame(frame)
        self.assertEqual(len(started_events), 1)
        self.assertGreater(track.buffered_ms, 40.0)

        # Barge-in clear_buffer() flushes track immediately and reports interrupted=True
        out.clear_buffer()
        self.assertEqual(track.buffered_ms, 0.0)
        self.assertEqual(len(finished_events), 1)
        self.assertTrue(finished_events[0].interrupted)

        await out.aclose()
        track.stop()


class TestOctophoneLiveKitEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_full_duplex_webrtc_io_ring_and_disconnect(self) -> None:
        received_ws_msgs: list[dict[str, Any]] = []
        server_rx_energy = asyncio.Event()
        server_pc: RTCPeerConnection | None = None
        server_mic: SineAudioTrack | None = None
        server_reader_task: asyncio.Task[Any] | None = None
        call_id = "call_lk_test_1"

        async def mock_octophone_server(ws: Any) -> None:
            nonlocal server_pc, server_mic, server_reader_task
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "protocol": "octophone/v1",
                        "heartbeat_ms": 30_000,
                        "bot": {
                            "id": "bot_lk",
                            "name": "LiveKit Agent",
                            "handle": "livekit",
                            "mode": "realtime",
                            "thread_id": "thr_bot_lk",
                        },
                    }
                )
            )

            async for raw in ws:
                msg = json.loads(raw)
                received_ws_msgs.append(msg)
                kind = msg.get("type")

                if kind == "call.create":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "call.ringing",
                                "call_id": call_id,
                                "mode": "realtime",
                                "ref": msg.get("ref"),
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "call.started",
                                "call_id": call_id,
                                "mode": "realtime",
                                "direction": "inbound",
                            }
                        )
                    )

                elif kind == "webrtc.join":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.joined",
                                "call_id": call_id,
                                "participant_id": "part_lk_1",
                                "ice_servers": [],
                                "participants": [],
                                "ref": msg.get("ref"),
                            }
                        )
                    )

                elif kind == "webrtc.publish":
                    server_pc = RTCPeerConnection()

                    @server_pc.on("track")
                    def _on_bot_track(track: MediaStreamTrack) -> None:
                        nonlocal server_reader_task

                        async def _read_bot_audio() -> None:
                            try:
                                while True:
                                    frame = await track.recv()
                                    arr = frame.to_ndarray()
                                    if arr.size > 0 and int(np.max(np.abs(arr))) > 500:
                                        server_rx_energy.set()
                            except Exception:
                                pass

                        server_reader_task = asyncio.create_task(_read_bot_audio())

                    await server_pc.setRemoteDescription(
                        RTCSessionDescription(sdp=msg["sdp"], type="offer")
                    )
                    answer = await server_pc.createAnswer()
                    await server_pc.setLocalDescription(answer)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.published",
                                "call_id": call_id,
                                "sdp": server_pc.localDescription.sdp,
                                "ref": msg.get("ref"),
                            }
                        )
                    )

                elif kind == "webrtc.connected":
                    assert server_pc is not None
                    server_mic = SineAudioTrack()
                    server_pc.addTransceiver(server_mic, direction="sendonly")
                    renego_offer = await server_pc.createOffer()
                    await server_pc.setLocalDescription(renego_offer)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.renegotiate",
                                "call_id": call_id,
                                "op_id": "op_lk_1",
                                "sdp": server_pc.localDescription.sdp,
                            }
                        )
                    )

                elif kind == "webrtc.answer":
                    assert server_pc is not None
                    await server_pc.setRemoteDescription(
                        RTCSessionDescription(sdp=msg["sdp"], type="answer")
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.ok",
                                "call_id": call_id,
                                "op": "answer",
                                "ref": msg.get("ref"),
                            }
                        )
                    )

                elif kind == "webrtc.leave":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.left",
                                "call_id": call_id,
                                "ref": msg.get("ref"),
                            }
                        )
                    )

        server = await websockets.serve(mock_octophone_server, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        io = OctophoneIO(
            token="op_bot_lk_test",
            url=f"ws://127.0.0.1:{port}/bot/v1",
            in_rate=16_000,
            out_rate=24_000,
        )
        try:
            ring_resp = await io.ring(reason="Deploy v2.4.1 ready for sign-off")
            self.assertEqual(ring_resp["call_id"], call_id)

            joined_call_id = await io.wait_for_call(timeout=10.0)
            self.assertEqual(joined_call_id, call_id)

            # 1. Verify incoming iPhone Opus audio arrives on OctophoneAudioInput as 16 kHz rtc.AudioFrame
            got_input_energy = False
            for _ in range(40):
                in_frame = await asyncio.wait_for(io.audio_input.__anext__(), timeout=5.0)
                self.assertEqual(in_frame.sample_rate, 16_000)
                self.assertEqual(in_frame.num_channels, 1)
                samples = np.frombuffer(in_frame.data, dtype=np.int16)
                if samples.size > 0 and int(np.max(np.abs(samples))) > 500:
                    got_input_energy = True
                    break
            self.assertTrue(got_input_energy, "Expected non-zero audio energy on OctophoneAudioInput")

            # 2. Push 24 kHz rtc.AudioFrames through OctophoneAudioOutput -> 48 kHz Opus -> simulated iPhone
            playback_done = asyncio.Event()
            io.audio_output.on("playback_finished", lambda _ev: playback_done.set())
            tone = make_sine_pcm16(24_000, 0.040)
            for _ in range(5):
                out_frame = rtc.AudioFrame(
                    data=tone,
                    sample_rate=24_000,
                    num_channels=1,
                    samples_per_channel=len(tone) // 2,
                )
                await io.audio_output.capture_frame(out_frame)
            io.audio_output.flush()

            await asyncio.wait_for(server_rx_energy.wait(), timeout=10.0)
            await asyncio.wait_for(playback_done.wait(), timeout=5.0)

            ready_msgs = [m for m in received_ws_msgs if m.get("type") == "bot.ready"]
            self.assertEqual(ready_msgs[0]["capabilities"]["mode"], "realtime")
        finally:
            await io.aclose()
            if server_reader_task is not None:
                server_reader_task.cancel()
            if server_mic is not None:
                server_mic.stop()
            if server_pc is not None:
                await server_pc.close()
            server.close()
            await server.wait_closed()


class TestLiveKitExampleSmoke(unittest.IsolatedAsyncioTestCase):
    async def test_example_session_and_attach(self) -> None:
        prev_token = os.environ.get("OCTOPHONE_TOKEN")
        prev_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["OCTOPHONE_TOKEN"] = prev_token or "op_bot_smoke"
        os.environ["GOOGLE_API_KEY"] = prev_key or "test_key"
        try:
            import bot as lk_example

            session = lk_example.build_session()
            self.assertEqual(session.llm.model, "gemini-3.8-live")
            io = OctophoneIO(token="op_bot_smoke")
            io.attach(session)
            self.assertIs(session.input.audio, io.audio_input)
            self.assertIs(session.output.audio, io.audio_output)
            self.assertIsNotNone(lk_example.bot)
            await io.aclose()
        finally:
            if prev_token is None:
                os.environ.pop("OCTOPHONE_TOKEN", None)
            if prev_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
