"""
Octophone Python SDK (async outbound WebSocket over `/bot/v1` + Direct WebRTC).

Supports:
  * Direct WebRTC audio-in / audio-out peers (`mode="realtime"`) — zero STT/TTS
    in Octophone; connect Pipecat, LiveKit, OpenAI Realtime, or Gemini Live
    straight to your iPhone (CallKit) or browser.
  * Managed voice & chat turns (`mode="text_bridge"`), sideband approval cards,
    and unified call transcripts.

Requires:
  * Core: `pip install websockets`
  * WebRTC peer: `pip install aiortc av numpy`
  * Pipecat transport: `pip install pipecat-ai aiortc av numpy`
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode

import websockets

DEFAULT_URL = "wss://api.octophone.dev/bot/v1"

HandlerFn = Callable[[Any], Awaitable[None] | None]


async def _maybe_await(result: Any) -> None:
    if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
        await result


@dataclass
class Turn:
    turn_id: str
    thread_id: str
    call_id: str | None
    channel: str
    user: dict[str, Any]
    text: str
    frames: list[dict[str, Any]]
    _send: Callable[[dict[str, Any]], Awaitable[None]]
    interrupted: asyncio.Event = field(default_factory=asyncio.Event)
    spoken_text: str = ""
    dropped_ms: int | None = None
    _finished: bool = False

    async def set_state(self, state: str, label: str | None = None) -> None:
        await self._send(
            {
                "type": "bot.state",
                "turn_id": self.turn_id,
                "call_id": self.call_id,
                "state": state,
                "label": label,
            }
        )

    async def delta(self, text: str) -> None:
        if not self.interrupted.is_set() and text:
            await self._send({"type": "reply.delta", "turn_id": self.turn_id, "text": text})

    async def card(
        self, title: str, body: str = "", actions: list[dict[str, str]] | None = None
    ) -> None:
        await self._send(
            {
                "type": "reply.card",
                "turn_id": self.turn_id,
                "title": title,
                "body": body,
                "actions": actions or [],
            }
        )

    async def done(self) -> None:
        if not self._finished:
            self._finished = True
            await self._send({"type": "reply.done", "turn_id": self.turn_id})


@dataclass
class CardAction:
    thread_id: str
    call_id: str | None
    message_id: str | None
    action_id: str
    _bot: Octophone

    async def say(self, text: str) -> None:
        if self.call_id:
            await self._bot.say_on_call(self.call_id, text)
        else:
            await self._bot.send_message(text)


class Octophone:
    """Async client for Octophone's `/bot/v1` WebSocket & Direct WebRTC SFU signaling."""

    def __init__(
        self,
        token: str | None = None,
        *,
        url: str | None = None,
        capabilities: dict[str, Any] | None = None,
        mode: str | None = None,
        reconnect_seconds: float = 2.0,
    ) -> None:
        self.token = (
            token
            or os.environ.get("OCTOPHONE_TOKEN")
            or os.environ.get("BOT_TOKEN")
            or ""
        )
        if not self.token:
            raise ValueError("Octophone requires a token (set OCTOPHONE_TOKEN or BOT_TOKEN)")

        self.url = url or os.environ.get("OCTOPHONE_URL") or DEFAULT_URL
        if capabilities is not None:
            self.capabilities = dict(capabilities)
        elif mode in ("realtime", "webrtc"):
            self.capabilities = {"mode": "realtime", "audio": True, "cards": True}
        else:
            self.capabilities = {"mode": mode or "text_bridge", "cards": True, "vision": True}

        self.reconnect_seconds = reconnect_seconds
        self.bot_info: dict[str, Any] | None = None

        self._connected_handler: HandlerFn | None = None
        self._turn_handler: HandlerFn | None = None
        self._card_handler: HandlerFn | None = None
        self._call_started_handler: HandlerFn | None = None
        self._call_ended_handler: HandlerFn | None = None
        self._call_text_handler: HandlerFn | None = None
        self._webrtc_handler: HandlerFn | None = None

        self._ws: Any = None
        self._run_task: asyncio.Task[Any] | None = None
        self._heartbeat_task: asyncio.Task[Any] | None = None
        self._ready_event = asyncio.Event()
        self._closed = False

        self._active_turns: dict[str, tuple[Turn, asyncio.Task[Any]]] = {}
        self._pending_requests: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._webrtc_sessions: dict[str, Any] = {}
        self._ref_seq = 0

    def on_connected(self, fn: HandlerFn):
        self._connected_handler = fn
        return fn

    def on_turn(self, fn: HandlerFn):
        self._turn_handler = fn
        return fn

    def on_card_action(self, fn: HandlerFn):
        self._card_handler = fn
        return fn

    def on_call_started(self, fn: HandlerFn):
        self._call_started_handler = fn
        return fn

    def on_call_ended(self, fn: HandlerFn):
        self._call_ended_handler = fn
        return fn

    def on_call_text(self, fn: HandlerFn):
        self._call_text_handler = fn
        return fn

    def on_webrtc_event(self, fn: HandlerFn):
        self._webrtc_handler = fn
        return fn

    @property
    def connected(self) -> bool:
        return self._ws is not None and self._ready_event.is_set()

    async def connect(self, timeout: float = 15.0) -> dict[str, Any]:
        """Start the outbound `/bot/v1` WebSocket in the background and await `hello`."""
        self._closed = False
        if self._run_task is None or self._run_task.done():
            self._ready_event.clear()
            self._run_task = asyncio.create_task(self.run())
        await asyncio.wait_for(self._ready_event.wait(), timeout=timeout)
        return self.bot_info or {}

    async def close(self) -> None:
        """Close the `/bot/v1` connection and all active WebRTC sessions."""
        self._closed = True
        for session in list(self._webrtc_sessions.values()):
            try:
                await session.leave()
            except Exception:
                pass
        self._webrtc_sessions.clear()

        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None

        ws = self._ws
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
            self._ws = None

        if self._run_task is not None:
            self._run_task.cancel()
            try:
                await self._run_task
            except (asyncio.CancelledError, Exception):
                pass
            self._run_task = None

    async def send(self, payload: dict[str, Any]) -> None:
        if self._ws is not None:
            await self._ws.send(json.dumps(payload))

    async def request(self, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        self._ref_seq += 1
        ref = f"py_{self._ref_seq}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_requests[ref] = fut
        try:
            await self.send({**payload, "ref": ref})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_requests.pop(ref, None)

    async def send_message(
        self,
        text: str,
        card: dict[str, Any] | None = None,
        *,
        call_id: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {"type": "message.create", "text": text, "card": card}
        if call_id is not None:
            payload["call_id"] = call_id
        await self.send(payload)

    async def send_card(
        self,
        title: str,
        body: str = "",
        actions: list[dict[str, str]] | None = None,
        *,
        call_id: str | None = None,
        text: str = "",
    ) -> None:
        """Push an interactive sideband card onto the live call screen (or chat thread)."""
        card = {
            "title": title,
            "body": body,
            "actions": actions or [],
        }
        await self.send_message(text, card=card, call_id=call_id)

    async def set_state(
        self,
        call_id: str | None,
        state: str,
        label: str | None = None,
    ) -> None:
        """Update the live call status indicator (`listening`, `thinking`, `speaking`, etc.)."""
        await self.send(
            {
                "type": "bot.state",
                "call_id": call_id,
                "state": state,
                "label": label,
            }
        )

    async def ring(
        self,
        greeting: str | None = None,
        reason: str | None = None,
        kind: str = "conversation",
    ) -> dict[str, Any]:
        """Ring the user's iPhone (CallKit) / browser and return `call.ringing` metadata."""
        payload: dict[str, Any] = {
            "type": "call.create",
            "kind": kind,
            "reason": reason or greeting,
        }
        if greeting is not None:
            payload["greeting"] = greeting
        return await self.request(payload)

    async def say_on_call(self, call_id: str, text: str) -> None:
        await self.send({"type": "call.say", "call_id": call_id, "text": text})

    async def send_transcript(
        self,
        call_id: str,
        text: str,
        *,
        role: str = "bot",
        delta: str | None = None,
        message_id: str | None = None,
        final: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "call.transcript",
            "call_id": call_id,
            "role": role,
            "text": text,
            "message_id": message_id,
            "final": final,
        }
        if delta is not None:
            payload["delta"] = delta
        return await self.request(payload)

    async def end_call(self, call_id: str, reason: str = "normal") -> dict[str, Any]:
        return await self.request({"type": "call.end", "call_id": call_id, "reason": reason})

    # Direct WebRTC signaling helpers

    async def join_webrtc(
        self,
        call_id: str,
        *,
        audio_track: Any = None,
        video_track: Any = None,
        publish: list[str] | None = None,
        connect_timeout: float = 15.0,
    ) -> Any:
        """Join an active call directly as an `aiortc` WebRTC media peer."""
        from octophone.webrtc import WebRTCCallSession

        session = WebRTCCallSession(
            self,
            call_id,
            publish=publish,
            connect_timeout=connect_timeout,
        )
        await session.join(audio_track=audio_track, video_track=video_track)
        return session

    async def webrtc_join(
        self, call_id: str, *, publish: list[str] | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "webrtc.join", "call_id": call_id}
        if publish is not None:
            payload["publish"] = publish
        return await self.request(payload)

    async def webrtc_publish(
        self, call_id: str, sdp: str, mids: dict[str, str]
    ) -> dict[str, Any]:
        return await self.request(
            {"type": "webrtc.publish", "call_id": call_id, "sdp": sdp, "mids": mids}
        )

    async def webrtc_connected(self, call_id: str) -> None:
        await self.send({"type": "webrtc.connected", "call_id": call_id})

    async def webrtc_answer(self, call_id: str, op_id: str, sdp: str) -> dict[str, Any]:
        return await self.request(
            {"type": "webrtc.answer", "call_id": call_id, "op_id": op_id, "sdp": sdp}
        )

    async def webrtc_close_offer(self, call_id: str, op_id: str, sdp: str) -> dict[str, Any]:
        return await self.request(
            {"type": "webrtc.close_offer", "call_id": call_id, "op_id": op_id, "sdp": sdp}
        )

    async def webrtc_mute(self, call_id: str, source: str, muted: bool) -> None:
        await self.send(
            {"type": "webrtc.mute", "call_id": call_id, "source": source, "muted": muted}
        )

    async def webrtc_leave(self, call_id: str) -> dict[str, Any]:
        return await self.request({"type": "webrtc.leave", "call_id": call_id})

    def _register_webrtc_session(self, call_id: str, session: Any) -> None:
        self._webrtc_sessions[call_id] = session

    def _unregister_webrtc_session(self, call_id: str, session: Any) -> None:
        if self._webrtc_sessions.get(call_id) is session:
            self._webrtc_sessions.pop(call_id, None)

    async def _heartbeat_loop(self, interval_seconds: float) -> None:
        try:
            while not self._closed and self._ws is not None:
                await asyncio.sleep(interval_seconds)
                if self._ws is not None:
                    ts = int(asyncio.get_running_loop().time() * 1000)
                    await self.send({"type": "ping", "ts": ts})
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def run(self) -> None:
        sep = "&" if "?" in self.url else "?"
        ws_url = f"{self.url}{sep}{urlencode({'token': self.token})}"

        while not self._closed:
            try:
                async with websockets.connect(ws_url) as ws:
                    self._ws = ws
                    await self.send({"type": "bot.ready", "capabilities": self.capabilities})
                    async for raw in ws:
                        msg = json.loads(raw)
                        await self._dispatch(msg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._closed:
                    break
                print(
                    f"[octophone] disconnected from {self.url} ({exc}); reconnecting in {self.reconnect_seconds}s..."
                )
                await asyncio.sleep(self.reconnect_seconds)
            finally:
                self._ws = None
                self._ready_event.clear()
                if self._heartbeat_task is not None:
                    self._heartbeat_task.cancel()
                    self._heartbeat_task = None
                for turn, task in list(self._active_turns.values()):
                    turn.interrupted.set()
                    task.cancel()
                self._active_turns.clear()
                for fut in list(self._pending_requests.values()):
                    if not fut.done():
                        fut.set_exception(ConnectionError("WebSocket disconnected"))
                self._pending_requests.clear()
                for session in list(self._webrtc_sessions.values()):
                    asyncio.create_task(
                        session._handle_signal({"type": "webrtc.closed", "reason": "disconnected"})
                    )
                self._webrtc_sessions.clear()

    async def _dispatch(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type") or ""
        ref = msg.get("ref")

        if ref and ref in self._pending_requests:
            fut = self._pending_requests.pop(ref)
            if not fut.done():
                if kind in ("error", "webrtc.error"):
                    fut.set_exception(RuntimeError(msg.get("code") or kind))
                else:
                    fut.set_result(msg)
            return

        if kind == "hello":
            self.bot_info = msg.get("bot") or {}
            heartbeat_ms = msg.get("heartbeat_ms") or 30_000
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
            self._heartbeat_task = asyncio.create_task(
                self._heartbeat_loop(max(5.0, heartbeat_ms / 1000.0))
            )
            self._ready_event.set()
            if self._connected_handler is not None:
                asyncio.create_task(_maybe_await(self._connected_handler(self.bot_info)))
            return

        if kind.startswith("webrtc."):
            call_id = msg.get("call_id")
            session = self._webrtc_sessions.get(call_id) if call_id else None
            if session is not None:
                asyncio.create_task(session._handle_signal(msg))
            if self._webrtc_handler is not None:
                asyncio.create_task(_maybe_await(self._webrtc_handler(msg)))
            return

        if kind == "call.started" and self._call_started_handler is not None:
            asyncio.create_task(_maybe_await(self._call_started_handler(msg)))
            return

        if kind == "call.ended":
            call_id = msg.get("call_id")
            session = self._webrtc_sessions.get(call_id) if call_id else None
            if session is not None:
                asyncio.create_task(
                    session._handle_signal(
                        {"type": "webrtc.closed", "reason": msg.get("reason", "ended")}
                    )
                )
            if self._call_ended_handler is not None:
                asyncio.create_task(_maybe_await(self._call_ended_handler(msg)))
            return

        if kind == "call.text" and self._call_text_handler is not None:
            asyncio.create_task(_maybe_await(self._call_text_handler(msg)))
            return

        if kind == "turn.create" and self._turn_handler is not None:
            turn = Turn(
                turn_id=msg["turn_id"],
                thread_id=msg.get("thread_id", ""),
                call_id=msg.get("call_id"),
                channel=msg.get("channel", "chat"),
                user=msg.get("user", {}),
                text=msg.get("input", {}).get("text", ""),
                frames=msg.get("input", {}).get("frames", []),
                _send=self.send,
            )

            async def _runner() -> None:
                try:
                    await _maybe_await(self._turn_handler(turn))
                except asyncio.CancelledError:
                    pass
                finally:
                    if not turn.interrupted.is_set():
                        await turn.done()
                    self._active_turns.pop(turn.turn_id, None)

            self._active_turns[turn.turn_id] = (turn, asyncio.create_task(_runner()))
            return

        if kind == "turn.interrupted":
            entry = self._active_turns.pop(msg.get("turn_id", ""), None)
            if entry:
                turn, task = entry
                turn.spoken_text = msg.get("spoken_text", "")
                turn.dropped_ms = msg.get("dropped_ms")
                turn.interrupted.set()
                task.cancel()
            return

        if kind == "card.action" and self._card_handler is not None:
            action = CardAction(
                thread_id=msg.get("thread_id", ""),
                call_id=msg.get("call_id"),
                message_id=msg.get("message_id"),
                action_id=msg.get("action_id", ""),
                _bot=self,
            )
            asyncio.create_task(_maybe_await(self._card_handler(action)))


__all__ = ["DEFAULT_URL", "Octophone", "CardAction", "Turn"]
