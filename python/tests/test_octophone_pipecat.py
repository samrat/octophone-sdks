"""
Unit + live WebRTC integration tests for Octophone Python SDK and Pipecat transport.

Run with:
  examples/pipecat/.venv/bin/python -m unittest discover -s test/python -v
"""

from __future__ import annotations

import asyncio
import json
import math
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "examples" / "pipecat"))

from pipecat.frames.frames import (  # noqa: E402
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.workers.runner import WorkerRunner  # noqa: E402

from octophone.pipecat import (  # noqa: E402
    OctophoneParams,
    OctophoneRunnerArguments,
    OctophoneTransport,
    OctophoneWebRTCTransport,
    run as run_pipecat_bot,
)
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


class EchoProcessor(FrameProcessor):
    """Records received InputAudioRawFrames and loops them back as OutputAudioRawFrames."""

    def __init__(self) -> None:
        super().__init__()
        self.received_energy = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            samples = np.frombuffer(frame.audio, dtype=np.int16)
            if samples.size > 0 and int(np.max(np.abs(samples))) > 500:
                self.received_energy.set()
            await self.push_frame(
                OutputAudioRawFrame(
                    audio=frame.audio,
                    sample_rate=frame.sample_rate,
                    num_channels=frame.num_channels,
                ),
                direction,
            )
            return
        await self.push_frame(frame, direction)


class TestPCMOutputAudioTrack(unittest.IsolatedAsyncioTestCase):
    async def test_resampling_and_barge_in_clear(self) -> None:
        track = PCMOutputAudioTrack()
        # Feed 24 kHz continuous sine in 20ms chunks (like Gemini Live) and verify zero gaps/padding
        tone_24k = make_sine_pcm16(24_000, 0.160, freq_hz=440.0)
        chunk_bytes = int(24_000 * 0.020) * 2
        for i in range(0, len(tone_24k), chunk_bytes):
            track.write_pcm(tone_24k[i : i + chunk_bytes], sample_rate=24_000, num_channels=1)
        self.assertGreater(track.buffered_ms, 120.0)

        f1 = await track.recv()
        f2 = await track.recv()
        f3 = await track.recv()
        self.assertEqual(f1.sample_rate, 48_000)
        self.assertEqual(f1.samples, 960)
        self.assertEqual(f1.time_base, Fraction(1, 48_000))
        self.assertEqual(f2.pts - f1.pts, 960)

        # Concatenate frames 2 and 3 (after FIR filter warm-up) and verify no zero-padding dropouts
        wave = np.concatenate(
            [f2.to_ndarray().reshape(-1), f3.to_ndarray().reshape(-1)]
        )
        self.assertEqual(wave.size, 1920)
        self.assertGreater(int(np.max(np.abs(wave))), 5000)
        # Check no run of >= 20 consecutive zeros anywhere in the 440 Hz sine wave
        zero_run = 0
        max_zero_run = 0
        for s in wave:
            if s == 0:
                zero_run += 1
                max_zero_run = max(max_zero_run, zero_run)
            else:
                zero_run = 0
        self.assertLess(max_zero_run, 20, f"Detected zero-padding dropout of {max_zero_run} samples")

        track.clear()
        self.assertEqual(track.buffered_ms, 0.0)
        f4 = await track.recv()
        arr4 = f4.to_ndarray().reshape(-1)
        self.assertEqual(int(np.max(np.abs(arr4))), 0)
        track.stop()


class TestOctophonePipecatEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_full_duplex_webrtc_pipeline_ring_and_transcripts(self) -> None:
        received_ws_msgs: list[dict[str, Any]] = []
        server_rx_energy = asyncio.Event()
        server_pc: RTCPeerConnection | None = None
        server_mic: SineAudioTrack | None = None
        server_reader_task: asyncio.Task[Any] | None = None
        call_id = "call_pipecat_test_1"

        async def mock_octophone_server(ws: Any) -> None:
            nonlocal server_pc, server_mic, server_reader_task
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "protocol": "octophone/v1",
                        "heartbeat_ms": 30_000,
                        "bot": {
                            "id": "bot_1",
                            "name": "Pipecat Agent",
                            "handle": "pipecat",
                            "mode": "realtime",
                            "thread_id": "thr_bot_1",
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
                                "webrtc": {
                                    "call_id": call_id,
                                    "room_topic": f"call:{call_id}",
                                    "signaling": "bot_ws",
                                },
                            }
                        )
                    )

                elif kind == "webrtc.join":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.joined",
                                "call_id": call_id,
                                "participant_id": "part_bot_1",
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
                                "op_id": "op_renego_1",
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

                elif kind == "call.transcript":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "call.transcript.ack",
                                "call_id": call_id,
                                "message_id": "msg_t1",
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

        try:
            # Deliberately omit sample rates on OctophoneParams to verify fallback from PipelineParams
            transport = OctophoneTransport(
                token="op_bot_test_token",
                url=f"ws://127.0.0.1:{port}/bot/v1",
                params=OctophoneParams(mirror_transcripts=True),
            )
            self.assertIs(OctophoneTransport, OctophoneWebRTCTransport)

            echo = EchoProcessor()
            pipeline = Pipeline([transport.input(), echo, transport.output()])
            worker = PipelineWorker(
                pipeline,
                params=PipelineParams(
                    audio_in_sample_rate=16_000,
                    audio_out_sample_rate=16_000,
                ),
            )

            connected_ev = asyncio.Event()
            disconnected_ev = asyncio.Event()

            @transport.event_handler("on_client_connected")
            async def _on_connected(t: Any, client: dict[str, Any]) -> None:
                self.assertIs(t, transport)
                self.assertEqual(client["call_id"], call_id)
                connected_ev.set()

            @transport.event_handler("on_client_disconnected")
            async def _on_disconnected(t: Any, client: dict[str, Any]) -> None:
                self.assertIs(t, transport)
                self.assertEqual(client["call_id"], call_id)
                disconnected_ev.set()
                await runner.cancel()

            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            runner_task = asyncio.create_task(runner.run())

            ring_resp = await transport.ring()
            self.assertEqual(ring_resp["call_id"], call_id)

            await asyncio.wait_for(connected_ev.wait(), timeout=10.0)
            await asyncio.wait_for(echo.received_energy.wait(), timeout=10.0)
            await asyncio.wait_for(server_rx_energy.wait(), timeout=10.0)

            await worker.queue_frames(
                [
                    TranscriptionFrame(text="Looks good", user_id="user", timestamp=""),
                    TTSTextFrame(text="Promoting v2.4.1 now.", text_type="sentence"),
                    TTSStoppedFrame(),
                ]
            )
            await asyncio.sleep(0.15)

            transcripts = [m for m in received_ws_msgs if m.get("type") == "call.transcript"]
            self.assertTrue(
                any(m.get("role") == "user" and m.get("text") == "Looks good" for m in transcripts),
                f"Expected user transcript in {transcripts}",
            )
            self.assertTrue(
                any(
                    m.get("role") == "bot" and "Promoting v2.4.1 now." in m.get("text", "")
                    for m in transcripts
                ),
                f"Expected bot transcript in {transcripts}",
            )

            ready_msgs = [m for m in received_ws_msgs if m.get("type") == "bot.ready"]
            self.assertEqual(ready_msgs[0]["capabilities"]["mode"], "realtime")

            await worker.cancel()
            await asyncio.wait_for(runner_task, timeout=10.0)
        finally:
            if not runner_task.done():
                await worker.cancel()
                runner_task.cancel()
                try:
                    await asyncio.wait_for(runner_task, timeout=3.0)
                except Exception:
                    pass
            await transport._teardown_call()
            if server_reader_task is not None:
                server_reader_task.cancel()
            if server_mic is not None:
                server_mic.stop()
            if server_pc is not None:
                await server_pc.close()
            server.close()
            await server.wait_closed()


class TestOctophonePipecatRunner(unittest.IsolatedAsyncioTestCase):
    async def _start_mock_server(self, *, auto_calls: list[str] | None = None, ring_call_id: str | None = None):
        server_pcs: dict[str, RTCPeerConnection] = {}
        ws_holder: dict[str, Any] = {}
        connected = asyncio.Event()
        joined_events: dict[str, asyncio.Event] = {}

        async def handler(ws: Any) -> None:
            ws_holder["ws"] = ws
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "protocol": "octophone/v1",
                        "heartbeat_ms": 30_000,
                        "bot": {
                            "id": "bot_1",
                            "name": "Runner Bot",
                            "handle": "runner",
                            "mode": "realtime",
                        },
                    }
                )
            )
            connected.set()

            if auto_calls:
                for cid in auto_calls:
                    joined_events[cid] = asyncio.Event()

            async for raw in ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                cid = msg.get("call_id")

                if kind == "call.create" and ring_call_id:
                    joined_events.setdefault(ring_call_id, asyncio.Event())
                    await ws.send(
                        json.dumps(
                            {
                                "type": "call.ringing",
                                "call_id": ring_call_id,
                                "mode": "realtime",
                                "ref": msg.get("ref"),
                            }
                        )
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "call.started",
                                "call_id": ring_call_id,
                                "mode": "realtime",
                                "direction": "outbound",
                            }
                        )
                    )

                elif kind == "webrtc.join" and cid:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.joined",
                                "call_id": cid,
                                "participant_id": f"part_{cid}",
                                "ice_servers": [],
                                "participants": [],
                                "ref": msg.get("ref"),
                            }
                        )
                    )

                elif kind == "webrtc.publish" and cid:
                    pc = RTCPeerConnection()
                    server_pcs[cid] = pc
                    await pc.setRemoteDescription(
                        RTCSessionDescription(sdp=msg["sdp"], type="offer")
                    )
                    answer = await pc.createAnswer()
                    await pc.setLocalDescription(answer)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.published",
                                "call_id": cid,
                                "sdp": pc.localDescription.sdp,
                                "ref": msg.get("ref"),
                            }
                        )
                    )

                elif kind == "webrtc.connected" and cid:
                    joined_events.setdefault(cid, asyncio.Event()).set()

                elif kind == "webrtc.leave" and cid:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.left",
                                "call_id": cid,
                                "ref": msg.get("ref"),
                            }
                        )
                    )

        server = await websockets.serve(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        return server, port, ws_holder, connected, joined_events, server_pcs

    async def test_runner_accepts_multiple_inbound_calls_with_zero_arg_transport(self) -> None:
        server, port, ws_holder, connected, _joined, server_pcs = await self._start_mock_server(
            auto_calls=["call_in_1", "call_in_2"]
        )
        seen_calls: list[str] = []
        disconnected_counts: dict[str, int] = {}
        call_connected_events = {
            "call_in_1": asyncio.Event(),
            "call_in_2": asyncio.Event(),
        }
        call_finished_events = {
            "call_in_1": asyncio.Event(),
            "call_in_2": asyncio.Event(),
        }

        async def bot(runner_args: OctophoneRunnerArguments) -> None:
            # Zero-arg OctophoneTransport() auto-binds to runner_args via ContextVar
            transport = OctophoneTransport()
            seen_calls.append(runner_args.call_id)
            self.assertEqual(transport.call_id, runner_args.call_id)

            pipeline = Pipeline([transport.input(), EchoProcessor(), transport.output()])
            worker = PipelineWorker(
                pipeline,
                params=PipelineParams(audio_in_sample_rate=16_000, audio_out_sample_rate=16_000),
            )

            @transport.event_handler("on_client_connected")
            async def _on_connected(_t: Any, _client: Any) -> None:
                call_connected_events[runner_args.call_id].set()

            @transport.event_handler("on_client_disconnected")
            async def _on_disconnected(_t: Any, _client: Any) -> None:
                disconnected_counts[runner_args.call_id] = (
                    disconnected_counts.get(runner_args.call_id, 0) + 1
                )
                await worker.cancel()

            runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
            await runner.add_workers(worker)
            await runner.run()
            call_finished_events[runner_args.call_id].set()

        runner_task = asyncio.create_task(
            run_pipecat_bot(
                bot,
                token="op_bot_runner_test",
                url=f"ws://127.0.0.1:{port}/bot/v1",
            )
        )
        try:
            await asyncio.wait_for(connected.wait(), timeout=5.0)
            ws = ws_holder["ws"]

            for cid in ("call_in_1", "call_in_2"):
                await ws.send(
                    json.dumps(
                        {
                            "type": "call.started",
                            "call_id": cid,
                            "mode": "realtime",
                            "direction": "inbound",
                        }
                    )
                )
                await asyncio.wait_for(call_connected_events[cid].wait(), timeout=10.0)
                await ws.send(
                    json.dumps({"type": "call.ended", "call_id": cid, "reason": "hangup"})
                )
                await asyncio.wait_for(call_finished_events[cid].wait(), timeout=10.0)

            self.assertEqual(seen_calls, ["call_in_1", "call_in_2"])
            self.assertEqual(disconnected_counts, {"call_in_1": 1, "call_in_2": 1})
        finally:
            runner_task.cancel()
            try:
                await asyncio.wait_for(runner_task, timeout=5.0)
            except (asyncio.CancelledError, Exception):
                pass
            for pc in server_pcs.values():
                await pc.close()
            server.close()
            await server.wait_closed()

    async def test_runner_ring_exits_after_call_ends(self) -> None:
        cid = "call_ring_1"
        server, port, ws_holder, connected, _joined, server_pcs = await self._start_mock_server(
            ring_call_id=cid
        )
        call_connected = asyncio.Event()

        async def bot(runner_args: OctophoneRunnerArguments) -> None:
            # Explicit runner_args form also works
            transport = OctophoneTransport(runner_args)
            pipeline = Pipeline([transport.input(), EchoProcessor(), transport.output()])
            worker = PipelineWorker(
                pipeline,
                params=PipelineParams(audio_in_sample_rate=16_000, audio_out_sample_rate=16_000),
            )

            @transport.event_handler("on_client_connected")
            async def _on_connected(_t: Any, _client: Any) -> None:
                call_connected.set()

            @transport.event_handler("on_client_disconnected")
            async def _on_disconnected(_t: Any, _client: Any) -> None:
                await worker.cancel()

            runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
            await runner.add_workers(worker)
            await runner.run()

        runner_task = asyncio.create_task(
            run_pipecat_bot(
                bot,
                token="op_bot_runner_ring",
                url=f"ws://127.0.0.1:{port}/bot/v1",
                ring=True,
            )
        )
        try:
            await asyncio.wait_for(connected.wait(), timeout=5.0)
            await asyncio.wait_for(call_connected.wait(), timeout=10.0)
            await ws_holder["ws"].send(
                json.dumps({"type": "call.ended", "call_id": cid, "reason": "hangup"})
            )
            await asyncio.wait_for(runner_task, timeout=10.0)
        finally:
            if not runner_task.done():
                runner_task.cancel()
            for pc in server_pcs.values():
                await pc.close()
            server.close()
            await server.wait_closed()


class TestExampleModuleSmoke(unittest.TestCase):
    def test_example_imports_and_pipeline_builder(self) -> None:
        import os

        prev_token = os.environ.get("OCTOPHONE_TOKEN")
        prev_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["OCTOPHONE_TOKEN"] = prev_token or "op_bot_smoke"
        os.environ["GOOGLE_API_KEY"] = prev_key or "test_key"
        try:
            import bot as pipecat_example

            transport = OctophoneTransport(token="op_bot_smoke")
            pipeline = pipecat_example.build_pipeline(transport)
            self.assertIsNotNone(pipeline)
        finally:
            if prev_token is None:
                os.environ.pop("OCTOPHONE_TOKEN", None)
            if prev_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
