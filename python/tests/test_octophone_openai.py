"""
Unit + live WebRTC integration tests for `octophone.openai` and `examples/openai/bot.py`.

Run with:
  examples/openai/.venv/bin/python -m unittest test.python.test_octophone_openai -v
"""

from __future__ import annotations

import asyncio
import base64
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

import os

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "examples" / "openai"))

os.environ.setdefault("OCTOPHONE_TOKEN", "op_bot_test")
import bot as openai_example  # noqa: E402
from octophone import Octophone  # noqa: E402
from octophone import openai as octophone_openai  # noqa: E402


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


class FakeOpenAILiveWS:
    """Offline mock for an OpenAI Live (`wss://api.openai.com/v1/live/sessions`) WebSocket."""

    def __init__(self) -> None:
        self.received_audio_energy = asyncio.Event()
        self.sent_events: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent_events.append(msg)
        if msg.get("type") == "session.input_audio.append" and msg.get("audio"):
            pcm = base64.b64decode(msg["audio"])
            samples = np.frombuffer(pcm, dtype=np.int16)
            if samples.size > 0 and int(np.max(np.abs(samples))) > 500:
                self.received_audio_energy.set()

    def push_event(self, event: dict[str, Any]) -> None:
        self._incoming.put_nowait(json.dumps(event))

    def close(self) -> None:
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


class TestOpenAIExampleEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_build_session_start_and_example_module(self) -> None:
        self.assertIsNotNone(openai_example.bot)
        self.assertEqual(octophone_openai.DEFAULT_MODEL, "gpt-live-1.1")
        self.assertEqual(octophone_openai.DEFAULT_VOICE, "marin")
        payload = octophone_openai.build_session_start(model="openai:gpt-live-1.1", voice="marin")
        self.assertEqual(payload["type"], "session.start")
        self.assertEqual(payload["session"]["model"], "gpt-live-1.1")
        self.assertEqual(payload["session"]["audio"]["format"], {"type": "audio/pcm", "rate": 24_000})
        self.assertEqual(payload["session"]["audio"]["output"], {"voice": "marin"})

    async def test_full_duplex_audio_barge_in_transcripts_and_approval_tool(self) -> None:
        received_ws_msgs: list[dict[str, Any]] = []
        server_rx_energy = asyncio.Event()
        server_pc: RTCPeerConnection | None = None
        server_mic: SineAudioTrack | None = None
        server_reader_task: asyncio.Task[Any] | None = None
        call_id = "call_openai_live_1"

        async def mock_octophone_server(ws: Any) -> None:
            nonlocal server_pc, server_mic, server_reader_task
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "protocol": "octophone/v1",
                        "heartbeat_ms": 30_000,
                        "bot": {
                            "id": "bot_oai",
                            "name": "OpenAI Live",
                            "handle": "openai",
                            "mode": "realtime",
                            "thread_id": "thr_bot_oai",
                        },
                    }
                )
            )
            async for raw in ws:
                msg = json.loads(raw)
                received_ws_msgs.append(msg)
                kind = msg.get("type")
                if kind == "webrtc.join":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "webrtc.joined",
                                "call_id": call_id,
                                "participant_id": "part_oai_1",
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
                                "op_id": "op_oai_1",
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

        bot = Octophone("op_bot_oai_test", url=f"ws://127.0.0.1:{port}/bot/v1", mode="realtime")
        fake_ws = FakeOpenAILiveWS()
        bridge_task: asyncio.Task[Any] | None = None
        peer = None

        async def handle_tool_call(fc: Any, _ws: Any) -> dict[str, Any] | None:
            if fc.name == "request_approval":
                args = fc.args or {}
                title = str(args.get("title") or "Deploy")
                await bot.send_card(
                    title=title,
                    body=str(args.get("body") or ""),
                    actions=[{"id": "approve", "label": "Approve", "style": "danger"}],
                    call_id=call_id,
                )
                return {"status": "card_sent", "title": title}
            return None

        try:
            await bot.connect()
            peer = await bot.join_webrtc(call_id)
            bridge_task = asyncio.create_task(
                octophone_openai.bridge_openai_live(
                    peer,
                    ws=fake_ws,
                    greeting="Say hi briefly.",
                    on_tool_call=handle_tool_call,
                    assistant_idle_s=0.08,
                    user_idle_s=0.08,
                )
            )

            # 1. Verify simulated iPhone mic audio arrives at OpenAI Live at 24 kHz PCM16
            await asyncio.wait_for(fake_ws.received_audio_energy.wait(), timeout=10.0)

            # 2. Push OpenAI Live events: session.started -> greeting, audio, transcripts, tool call
            fake_ws.push_event({"type": "session.started", "session": {"id": "live_1", "model": "gpt-live-1.1"}})
            pcm_24k = make_sine_pcm16(24_000, 0.160)
            fake_ws.push_event({"type": "session.input_transcript.delta", "delta": "Deploy to production"})
            fake_ws.push_event(
                {
                    "type": "session.output_audio.delta",
                    "delta": base64.b64encode(pcm_24k).decode("ascii"),
                }
            )
            fake_ws.push_event({"type": "session.output_transcript.delta", "delta": "Sent the approval card."})
            fake_ws.push_event(
                {
                    "type": "response.event",
                    "delegation_id": "del_1",
                    "event": {
                        "type": "response.output_item.done",
                        "item": {
                            "type": "function_call",
                            "call_id": "call_fc_1",
                            "name": "request_approval",
                            "arguments": json.dumps({"title": "Deploy v2.4.1", "body": "Ready for prod"}),
                        },
                    },
                }
            )

            # Verify simulated iPhone receives non-zero Opus audio from OpenAI Live
            await asyncio.wait_for(server_rx_energy.wait(), timeout=10.0)
            await asyncio.sleep(0.2)

            # Verify greeting sent via session.commentary.append
            greetings = [e for e in fake_ws.sent_events if e.get("type") == "session.commentary.append"]
            self.assertEqual(len(greetings), 1)
            self.assertEqual(greetings[0]["content"], "Say hi briefly.")

            # Verify approval card + response.item.create tool output + mirrored transcripts
            cards = [m for m in received_ws_msgs if m.get("type") == "message.create" and m.get("card")]
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["card"]["title"], "Deploy v2.4.1")

            tool_outputs = [
                e
                for e in fake_ws.sent_events
                if e.get("type") == "response.item.create"
                and (e.get("item") or {}).get("type") == "function_call_output"
            ]
            self.assertEqual(len(tool_outputs), 1)
            self.assertEqual(tool_outputs[0]["item"]["call_id"], "call_fc_1")

            transcripts = [m for m in received_ws_msgs if m.get("type") == "call.transcript"]
            self.assertTrue(any(m["role"] == "user" and m["text"] == "Deploy to production" for m in transcripts))
            self.assertTrue(any(m["role"] == "bot" and m["text"] == "Sent the approval card." for m in transcripts))

            # 3. Verify full-duplex barge-in (`session.input_transcript.delta` clears buffered output audio)
            peer.audio_track.write_pcm(make_sine_pcm16(24_000, 0.200), sample_rate=24_000)
            self.assertGreater(peer.audio_track.buffered_ms, 100.0)
            fake_ws.push_event({"type": "session.input_transcript.delta", "delta": "Wait"})
            await asyncio.sleep(0.1)
            self.assertEqual(peer.audio_track.buffered_ms, 0.0)
        finally:
            fake_ws.close()
            if peer is not None:
                await peer.leave()
            if bridge_task is not None:
                if not bridge_task.done():
                    bridge_task.cancel()
                await asyncio.gather(bridge_task, return_exceptions=True)
            await bot.close()
            if server_reader_task is not None:
                server_reader_task.cancel()
            if server_mic is not None:
                server_mic.stop()
            if server_pc is not None:
                await server_pc.close()
            server.close()
            await server.wait_closed()


if __name__ == "__main__":
    unittest.main()
