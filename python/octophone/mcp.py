"""
Zero-dependency Octophone MCP server (`octophone mcp`) with Direct WebRTC audio-in/out.

Runs locally inside Claude Code, Antigravity, Cursor, Codex, or any MCP host:
  * Connects to Octophone's `/bot/v1` WebSocket as a Direct WebRTC (`mode="realtime"`) peer.
  * Bridges 48 kHz Opus voice audio directly to OpenAI Live (`OPENAI_API_KEY`) or
    Gemini Live (`GOOGLE_API_KEY` / `GEMINI_API_KEY`).
  * Lets the coding agent start/end calls, inject fresh codebase context mid-call
    (`inject_context`), push interactive approval cards (`send_card`), and extract
    live transcripts, structured notes, decisions, and `needs_info` questions
    (`get_call`, `wait_for_call_event`).

All diagnostic logs go to stderr so stdout stays strictly JSON-RPC 2.0.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import subprocess
import sys
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs, urlsplit

from octophone import CardAction, DEFAULT_URL, Octophone

PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "octophone", "version": "0.2.0"}
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 41415

MAX_WAIT_SECONDS = 55.0
MAX_CALL_HISTORY = 30
MAX_EVENT_BUFFER = 200

PROMPTS: dict[str, str] = {
    "checkin": (
        "You are {bot_name}, a concise, helpful AI engineering assistant on a live voice call "
        "on behalf of the user's coding agent.\n\n"
        "VOICE RULES:\n"
        "1. Open immediately with the main update or question from the briefing in 1-2 natural sentences.\n"
        "2. Keep every spoken reply short and natural (1-3 sentences, zero markdown).\n"
        "3. If the coding agent injects new context mid-call, incorporate it smoothly into the conversation.\n"
        "4. If the user asks a specific codebase question not covered by the briefing, call "
        "`ask_coding_agent` with the question and tell the user you're checking with their coding session.\n"
        "5. Whenever the user gives answers, decisions, or instructions, call `save_notes`.\n"
        "6. When the user is ready to wrap up, call `save_notes` if needed, call `hang_up`, "
        "say a quick 1-sentence goodbye, and stop talking.\n\n"
        "--- BRIEFING ---\n{brief}\n--- END BRIEFING ---"
    ),
    "alert": (
        "You are {bot_name}, a calm, concise AI engineering assistant calling with an urgent alert "
        "from the user's coding session or system.\n\n"
        "VOICE RULES:\n"
        "1. Open immediately by explaining WHAT went wrong in 1-2 plain-English sentences.\n"
        "2. Ask how the user wants the coding agent to handle it.\n"
        "3. Keep replies crisp (1-3 short sentences, zero markdown).\n"
        "4. If the user asks for details not in the briefing, call `ask_coding_agent`.\n"
        "5. Capture the user's instructions via `save_notes`, then call `hang_up` when ready to wrap up.\n\n"
        "--- ALERT CONTEXT ---\n{brief}\n--- END ALERT CONTEXT ---"
    ),
    "grill": (
        "You are {bot_name}, a sharp, collegial senior technical interviewer running a voice design review.\n\n"
        "VOICE RULES:\n"
        "1. Ask ONE question at a time, leading with a concrete recommended answer and brief why.\n"
        "2. Keep every spoken turn crisp (1-3 short sentences, zero markdown).\n"
        "3. Record every resolved decision immediately via `record_decision`.\n"
        "4. If the user asks a codebase detail not in the briefing, call `ask_coding_agent`.\n"
        "5. Once all branches are resolved (or the user wants to wrap up), call `save_summary`, "
        "then `hang_up`, say a quick goodbye, and stop talking.\n\n"
        "--- BRIEFING ---\n{brief}\n--- END BRIEFING ---"
    ),
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "start_call",
        "description": (
            "Ring the user's iPhone over Octophone Direct WebRTC (48 kHz Opus) with a live "
            "OpenAI Live or Gemini Live voice session. Returns immediately with call_id by default "
            "(avoiding tool timeouts); follow up with wait_for_call_event, get_call, inject_context, "
            "send_card, or end_call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "Short topic or reason for the call (e.g. 'Deploy sign-off', 'Auth redesign').",
                },
                "brief": {
                    "type": "string",
                    "description": "Detailed context, codebase facts, questions, or error logs for the voice model.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["checkin", "alert", "grill", "custom"],
                    "default": "checkin",
                    "description": "Call style: checkin (default), alert (urgent), grill (design interview), or custom.",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional full system instruction override (used for mode='custom' or custom persona).",
                },
                "greeting": {
                    "type": "string",
                    "description": "Optional custom opening prompt spoken when the user answers.",
                },
                "bot_name": {
                    "type": "string",
                    "description": "Optional spoken assistant identity for this call (defaults to the configured MCP client name).",
                },
                "wait_for_answer": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, wait up to ring_timeout_seconds for the user to answer before returning.",
                },
                "ring_timeout_seconds": {
                    "type": "number",
                    "default": 45,
                    "description": "Max seconds to ring before timing out (default 45).",
                },
            },
            "required": ["topic"],
        },
    },
    {
        "name": "inject_context",
        "description": (
            "Inject fresh context, codebase findings, test results, or instructions into an active "
            "(or currently ringing) Octophone voice call. If the call is still ringing, the context is "
            "queued and delivered as soon as the live voice session starts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Context or answer to inject into the live voice session.",
                },
                "call_id": {
                    "type": "string",
                    "description": "Target call_id (defaults to the current active/ringing call).",
                },
                "speak_now": {
                    "type": "boolean",
                    "default": True,
                    "description": "If true (default), prompt the voice model to share this update naturally; if false, add as background context.",
                },
                "question_id": {
                    "type": "string",
                    "description": "Optional pending question_id from a needs_info event that this context answers.",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "get_call",
        "description": (
            "Extract state and context from a live or completed Octophone call: status, verbatim "
            "transcript (optionally incremental via since_index), saved notes/instructions, resolved "
            "decisions, pending needs_info questions, and approval card taps."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "call_id": {
                    "type": "string",
                    "description": "Target call_id (defaults to the active or most recent call).",
                },
                "since_index": {
                    "type": "integer",
                    "default": 0,
                    "description": "Only return transcript turns starting at this 0-based index.",
                },
            },
        },
    },
    {
        "name": "wait_for_call_event",
        "description": (
            "Wait up to timeout_seconds (default 30, max 55) for the next event on an active "
            "Octophone call (answered, transcript, needs_info, notes_saved, "
            "decision_recorded, card_action, call_ended). Use in a loop during a "
            "call to respond to needs_info questions via inject_context or wait until call_ended."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "call_id": {
                    "type": "string",
                    "description": "Optional call_id to filter events for a specific call.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 30,
                    "description": "Max seconds to wait before returning a timeout snapshot (1-55, default 30).",
                },
                "events": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of event types to wait for (e.g. ['needs_info', 'call_ended']).",
                },
            },
        },
    },
    {
        "name": "send_card",
        "description": (
            "Push an interactive approval/action card onto the live Octophone call screen "
            "(or into the bot's chat thread if no call is active). User taps arrive as card_action events."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Card title."},
                "body": {"type": "string", "description": "Optional card body text."},
                "actions": {
                    "type": "array",
                    "description": "Action buttons: list of {id, label, style?} objects or plain label strings.",
                    "items": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "label": {"type": "string"},
                                    "style": {"type": "string"},
                                },
                                "required": ["label"],
                            },
                        ]
                    },
                },
                "call_id": {
                    "type": "string",
                    "description": "Optional call_id (defaults to the active call if one exists).",
                },
            },
            "required": ["title"],
        },
    },
    {
        "name": "end_call",
        "description": "End an active or ringing Octophone call, optionally injecting a brief closing note first.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "call_id": {
                    "type": "string",
                    "description": "Target call_id (defaults to the active/ringing call).",
                },
                "closing_note": {
                    "type": "string",
                    "description": "Optional closing line injected to the voice model right before hanging up.",
                },
                "reason": {
                    "type": "string",
                    "default": "completed",
                    "description": "Short end reason (default 'completed').",
                },
            },
        },
    },
    {
        "name": "list_calls",
        "description": "List active and recent calls placed during this MCP session.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "send_message",
        "description": "Send an async chat message (and optional interactive card) to the user without ringing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Message text."},
                "card": {
                    "type": "object",
                    "description": "Optional interactive card {title, body?, actions?}.",
                },
                "call_id": {
                    "type": "string",
                    "description": "Optional call_id to associate the message with.",
                },
            },
            "required": ["text"],
        },
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_hms() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _slugify(label: str, idx: int) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in label.strip().lower()).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or f"action_{idx + 1}"


def normalize_card_actions(raw: list[Any] | None) -> list[dict[str, str]]:
    if not raw:
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        if isinstance(item, str):
            label = item.strip()
            if not label:
                continue
            action_id = _slugify(label, idx)
            style = None
        elif isinstance(item, dict):
            label = str(item.get("label") or item.get("id") or "").strip()
            if not label:
                continue
            action_id = str(item.get("id") or _slugify(label, idx)).strip() or _slugify(label, idx)
            style = item.get("style")
        else:
            continue
        base = action_id
        n = 2
        while action_id in seen:
            action_id = f"{base}_{n}"
            n += 1
        seen.add(action_id)
        entry: dict[str, str] = {"id": action_id, "label": label}
        if isinstance(style, str) and style.strip():
            entry["style"] = style.strip()
        out.append(entry)
    return out


def resolve_provider(explicit: str | None = None) -> str:
    """Resolve realtime voice provider (`openai` or `gemini`) from explicit arg or env vars."""
    if explicit:
        norm = explicit.strip().lower()
        if norm in ("openai", "gemini"):
            return norm
        raise ValueError(f"Unsupported provider {explicit!r}; expected 'openai' or 'gemini'.")
    env_provider = (os.environ.get("OCTOPHONE_MCP_PROVIDER") or "").strip().lower()
    if env_provider in ("openai", "gemini"):
        return env_provider
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    raise ValueError(
        "No realtime voice API key found. Set OPENAI_API_KEY (for OpenAI Live) "
        "or GOOGLE_API_KEY / GEMINI_API_KEY (for Gemini Live)."
    )


def build_gemini_tools(mode: str) -> list[Any]:
    """Build Gemini Live function declarations for notes, decisions, ask_coding_agent, and hang_up."""
    from google.genai import types

    ask_agent_decl = types.FunctionDeclaration(
        name="ask_coding_agent",
        description=(
            "Ask the user's coding agent (Claude Code / Antigravity / Cursor) a question when the "
            "user asks for codebase details, file contents, or live status not present in the briefing."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "question": types.Schema(
                    type=types.Type.STRING,
                    description="Concrete question for the coding agent to answer and inject back.",
                ),
            },
            required=["question"],
        ),
    )

    hang_up_decl = types.FunctionDeclaration(
        name="hang_up",
        description="End the voice call after saving notes/summary and saying a brief goodbye.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "reason": types.Schema(
                    type=types.Type.STRING,
                    description="Short reason for ending the call (e.g. 'completed', 'acknowledged').",
                ),
            },
        ),
    )

    if mode == "grill":
        decls = [
            types.FunctionDeclaration(
                name="record_decision",
                description="Record a resolved design or product decision immediately once agreed.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "topic": types.Schema(type=types.Type.STRING),
                        "decision": types.Schema(type=types.Type.STRING),
                        "rationale": types.Schema(type=types.Type.STRING),
                        "alternatives_rejected": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                    },
                    required=["topic", "decision"],
                ),
            ),
            types.FunctionDeclaration(
                name="save_summary",
                description="Save the final design summary before calling hang_up.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "summary": types.Schema(type=types.Type.STRING),
                        "next_steps": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                        "out_of_scope": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                        "open_questions": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                    },
                    required=["summary"],
                ),
            ),
            ask_agent_decl,
            hang_up_decl,
        ]
    else:
        decls = [
            types.FunctionDeclaration(
                name="save_notes",
                description="Save structured notes, answers, and user instructions for the coding agent.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "summary": types.Schema(type=types.Type.STRING),
                        "notes": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                        "user_instructions": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                    },
                    required=["summary"],
                ),
            ),
            ask_agent_decl,
            hang_up_decl,
        ]

    return [types.Tool(function_declarations=decls)]


@dataclass
class CallRecord:
    call_id: str
    direction: str  # "outbound" | "inbound"
    topic: str
    brief: str
    mode: str
    provider: str
    bot_name: str
    system_prompt: str | None = None
    greeting: str | None = None
    status: str = "ringing"  # "ringing" | "active" | "ended" | "error"
    started_at: str = field(default_factory=_utc_now)
    answered_at: str | None = None
    ended_at: str | None = None
    end_reason: str | None = None
    error: str | None = None

    transcript: list[dict[str, str]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    pending_questions: list[dict[str, Any]] = field(default_factory=list)
    card_actions: list[dict[str, Any]] = field(default_factory=list)
    injected_context: list[dict[str, Any]] = field(default_factory=list)

    # Runtime handles (not serialized)
    peer: Any = field(default=None, repr=False)
    live_handle: Any = field(default=None, repr=False)
    pending_injections: list[tuple[str, bool]] = field(default_factory=list, repr=False)
    answered_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    ended_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    prejoin_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    bridge_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    ring_timeout_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    hangup_requested: bool = field(default=False, repr=False)
    goodbye_turn_done: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def build_system_instruction(self) -> str:
        brief_text = self.brief.strip() or f"Topic: {self.topic}"
        if self.system_prompt:
            return (
                self.system_prompt.replace("{bot_name}", self.bot_name)
                .replace("{brief}", brief_text)
                .replace("{topic}", self.topic)
            )
        template = PROMPTS.get(self.mode, PROMPTS["checkin"])
        return template.format(bot_name=self.bot_name, brief=brief_text)

    def build_greeting(self) -> str:
        if self.greeting:
            return self.greeting
        if self.direction == "inbound":
            return (
                f"Greet the user warmly as {self.bot_name} in one short sentence and ask how you can help."
            )
        if self.mode == "alert":
            return (
                f"Introduce yourself briefly as {self.bot_name} calling with an alert about '{self.topic}'. "
                "Explain what went wrong in 1-2 short sentences and ask how they want to handle it."
            )
        if self.mode == "grill":
            return (
                f"Say a quick hello as {self.bot_name} calling to walk through '{self.topic}', "
                "and immediately ask the first decision with your recommended answer."
            )
        return (
            f"Say a quick hello as {self.bot_name} calling about '{self.topic}', "
            "and share the main update or question from the briefing in 1-2 short sentences."
        )

    def to_summary(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "direction": self.direction,
            "status": self.status,
            "topic": self.topic,
            "mode": self.mode,
            "provider": self.provider,
            "started_at": self.started_at,
            "answered_at": self.answered_at,
            "ended_at": self.ended_at,
            "end_reason": self.end_reason,
            "transcript_count": len(self.transcript),
            "notes_count": len(self.notes),
            "decisions_count": len(self.decisions),
            "pending_questions_count": sum(
                1 for q in self.pending_questions if not q.get("answered")
            ),
            "card_actions_count": len(self.card_actions),
        }

    def to_detail(self, *, since_index: int = 0) -> dict[str, Any]:
        start = max(0, since_index)
        return {
            "call_id": self.call_id,
            "direction": self.direction,
            "status": self.status,
            "topic": self.topic,
            "brief": self.brief,
            "mode": self.mode,
            "provider": self.provider,
            "bot_name": self.bot_name,
            "started_at": self.started_at,
            "answered_at": self.answered_at,
            "ended_at": self.ended_at,
            "end_reason": self.end_reason,
            "error": self.error,
            "transcript": self.transcript[start:],
            "next_transcript_index": len(self.transcript),
            "notes": self.notes,
            "decisions": self.decisions,
            "summary": self.summary,
            "pending_questions": [q for q in self.pending_questions if not q.get("answered")],
            "card_actions": self.card_actions,
            "injected_context": self.injected_context,
        }


BridgeRunner = Callable[
    [
        "OctophoneMCPServer",
        CallRecord,
        Any,
        Callable[[Any, Any], Awaitable[dict[str, Any] | None]],
        Callable[[Any], Awaitable[None]],
        Callable[[str, str], Awaitable[None]],
    ],
    Awaitable[None],
]
ContextInjector = Callable[[CallRecord, str, bool], Awaitable[None]]


async def _default_inject_context(record: CallRecord, text: str, speak_now: bool) -> None:
    if record.live_handle is None:
        raise RuntimeError("Live voice session is not active")
    if record.provider == "gemini":
        from octophone.gemini import inject_gemini_context

        await inject_gemini_context(record.live_handle, text, speak_now=speak_now)
    else:
        from octophone.openai import inject_openai_context

        await inject_openai_context(record.live_handle, text, speak_now=speak_now)


async def _default_bridge_runner(
    server: OctophoneMCPServer,
    record: CallRecord,
    peer: Any,
    on_tool_call: Callable[[Any, Any], Awaitable[dict[str, Any] | None]],
    on_session_ready: Callable[[Any], Awaitable[None]],
    on_transcript: Callable[[str, str], Awaitable[None]],
) -> None:
    system_instruction = record.build_system_instruction()
    greeting = record.build_greeting()

    if record.provider == "gemini":
        from octophone.gemini import DEFAULT_MODEL, bridge_gemini_live, build_live_config

        model = server.model or os.environ.get("OCTOPHONE_GEMINI_LIVE_MODEL") or DEFAULT_MODEL
        voice = server.voice or os.environ.get("OCTOPHONE_GEMINI_VOICE") or "Charon"
        live_config = build_live_config(
            voice=voice,
            system_instruction=system_instruction,
            tools=build_gemini_tools(record.mode),
        )
        await bridge_gemini_live(
            peer,
            api_key=server.api_key,
            model=model,
            voice=voice,
            config=live_config,
            greeting=greeting,
            video_in=server.video,
            mirror_transcripts=True,
            on_tool_call=on_tool_call,
            on_session_ready=on_session_ready,
            on_transcript=on_transcript,
        )
    else:
        from octophone.openai import DEFAULT_MODEL, DEFAULT_VOICE, bridge_openai_live

        model = server.model or os.environ.get("OCTOPHONE_OPENAI_LIVE_MODEL") or DEFAULT_MODEL
        voice = server.voice or os.environ.get("OCTOPHONE_OPENAI_VOICE") or DEFAULT_VOICE
        await bridge_openai_live(
            peer,
            api_key=server.api_key,
            model=model,
            voice=voice,
            instructions=system_instruction,
            greeting=greeting,
            mirror_transcripts=True,
            on_tool_call=on_tool_call,
            on_session_ready=on_session_ready,
            on_transcript=on_transcript,
        )


@dataclass
class _EventWaiter:
    filter_fn: Callable[[dict[str, Any]], bool]
    future: asyncio.Future[dict[str, Any]]


class OctophoneMCPServer:
    """Core MCP server + live Direct WebRTC call coordinator."""

    def __init__(
        self,
        *,
        token: str | None = None,
        url: str | None = None,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        bot_name: str | None = None,
        video: bool = False,
        quiet: bool = False,
        idle_disconnect_seconds: float = 5.0,
        bot_factory: Callable[[], Octophone] | None = None,
        bridge_runner: BridgeRunner | None = None,
        context_injector: ContextInjector | None = None,
    ) -> None:
        self.token = token or os.environ.get("OCTOPHONE_TOKEN") or ""
        self.url = url or os.environ.get("OCTOPHONE_URL") or DEFAULT_URL
        self.explicit_provider = provider
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.bot_name = bot_name or os.environ.get("OCTOPHONE_MCP_BOT_NAME") or "Octophone"
        self.video = video
        self.quiet = quiet
        self.idle_disconnect_seconds = max(0.0, float(idle_disconnect_seconds))

        self._bot_factory = bot_factory
        self._bridge_runner = bridge_runner or _default_bridge_runner
        self._context_injector = context_injector or _default_inject_context

        self._bot: Octophone | None = None
        self._connect_lock = asyncio.Lock()
        self._idle_disconnect_task: asyncio.Task[Any] | None = None
        self._calls: dict[str, CallRecord] = {}
        self._call_order: deque[str] = deque(maxlen=MAX_CALL_HISTORY)
        self._events: deque[dict[str, Any]] = deque(maxlen=MAX_EVENT_BUFFER)
        self._waiters: list[_EventWaiter] = []
        self._closed = False

    def _log(self, msg: str) -> None:
        if not self.quiet:
            print(f"[octophone-mcp] {msg}", file=sys.stderr, flush=True)

    def _resolve_provider(self) -> str:
        provider = resolve_provider(self.explicit_provider)
        if provider == "gemini" and self._bridge_runner is _default_bridge_runner:
            try:
                import google.genai  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    'Gemini Live requires google-genai. Run with: uvx --from "octophone[gemini]" octophone mcp --gemini'
                ) from exc
        return provider

    def _has_active_calls(self) -> bool:
        return any(rec.status in ("ringing", "active") for rec in self._calls.values())

    def _cancel_idle_disconnect(self) -> None:
        task = self._idle_disconnect_task
        self._idle_disconnect_task = None
        if task is not None and not task.done():
            task.cancel()

    def _schedule_idle_disconnect(self) -> None:
        if self._closed or self.idle_disconnect_seconds <= 0 or self._has_active_calls():
            return
        self._cancel_idle_disconnect()

        async def _disconnect_when_idle() -> None:
            try:
                await asyncio.sleep(self.idle_disconnect_seconds)
            except asyncio.CancelledError:
                return
            async with self._connect_lock:
                if self._closed or self._has_active_calls() or self._bot is None:
                    return
                bot = self._bot
                self._bot = None
                try:
                    await bot.close()
                except Exception:
                    pass
                self._log("disconnected idle /bot/v1 socket")

        self._idle_disconnect_task = asyncio.create_task(_disconnect_when_idle())

    async def ensure_connected(self) -> Octophone:
        self._cancel_idle_disconnect()
        async with self._connect_lock:
            if self._bot is not None and self._bot.connected:
                return self._bot
            if self._bot is None:
                if self._bot_factory is not None:
                    bot = self._bot_factory()
                else:
                    if not self.token:
                        raise RuntimeError(
                            "OCTOPHONE_TOKEN is not set. Pass --token or set OCTOPHONE_TOKEN in MCP env."
                        )
                    if self.token.startswith(("op_line_", "op_pair_")):
                        raise RuntimeError(
                            "OCTOPHONE_TOKEN looks like a phone pairing key. Use a bot contact token (op_bot_...) instead."
                        )
                    bot = Octophone(token=self.token, url=self.url, mode="realtime")
                self._bind_bot_handlers(bot)
                self._bot = bot

            try:
                await self._bot.connect(timeout=15.0)
            except asyncio.TimeoutError as exc:
                bot = self._bot
                self._bot = None
                try:
                    await bot.close()
                except Exception:
                    pass
                raise RuntimeError(
                    f"Timed out connecting to Octophone gateway ({self.url}). "
                    "Check that the gateway is reachable and OCTOPHONE_URL / OCTOPHONE_TOKEN are valid."
                ) from exc
            info = self._bot.bot_info or {}
            if self.bot_name == "Octophone" and info.get("name"):
                self.bot_name = str(info["name"])
            self._log(
                f"connected @{info.get('handle') or info.get('name') or 'bot'} ({self.url})"
            )
            return self._bot

    def _bind_bot_handlers(self, bot: Octophone) -> None:
        @bot.on_call_started
        async def _on_call_started(ev: dict[str, Any]) -> None:
            await self._handle_call_started(ev)

        @bot.on_call_ended
        async def _on_call_ended(ev: dict[str, Any]) -> None:
            await self._handle_call_ended(ev)

        @bot.on_card_action
        async def _on_card_action(action: CardAction) -> None:
            await self._handle_card_action(action)

    def _emit_event(self, event: dict[str, Any]) -> None:
        event.setdefault("ts", _utc_now())
        for idx, waiter in enumerate(list(self._waiters)):
            if waiter.future.done():
                self._waiters.remove(waiter)
                continue
            if waiter.filter_fn(event):
                self._waiters.remove(waiter)
                waiter.future.set_result(event)
                return
        self._events.append(event)

    def _register_call(self, record: CallRecord) -> None:
        self._calls[record.call_id] = record
        if record.call_id in self._call_order:
            self._call_order.remove(record.call_id)
        self._call_order.appendleft(record.call_id)
        while len(self._calls) > MAX_CALL_HISTORY:
            for cid in list(self._calls):
                if cid not in self._call_order and self._calls[cid].status in ("ended", "error"):
                    self._calls.pop(cid, None)
                    break
            else:
                break

    def _resolve_call(self, call_id: str | None, *, active_only: bool = False) -> CallRecord | None:
        if call_id:
            rec = self._calls.get(call_id)
            if rec is None:
                return None
            if active_only and rec.status not in ("ringing", "active"):
                return None
            return rec
        for cid in self._call_order:
            rec = self._calls.get(cid)
            if rec is None:
                continue
            if active_only and rec.status not in ("ringing", "active"):
                continue
            return rec
        return None

    async def _handle_call_started(self, ev: dict[str, Any]) -> None:
        call_id = str(ev.get("call_id") or "")
        if not call_id:
            return

        record = self._calls.get(call_id)
        if record is None:
            # Outbound-only MCP server: do not answer unsolicited inbound calls
            # (no coding session owns or is listening for them).
            self._log(f"declining unsolicited inbound call {call_id} (outbound-only MCP)")
            if self._bot is not None and self._bot.connected:
                try:
                    await self._bot.end_call(call_id, reason="outbound_only")
                except Exception:
                    pass
            return

        if record.ring_timeout_task is not None and not record.ring_timeout_task.done():
            record.ring_timeout_task.cancel()
        record.status = "active"
        record.answered_at = _utc_now()
        record.answered_event.set()
        self._emit_event({"type": "answered", "call_id": call_id})

        if record.bridge_task is None or record.bridge_task.done():
            record.bridge_task = asyncio.create_task(self._run_call_bridge(record))

    async def _handle_call_ended(self, ev: dict[str, Any]) -> None:
        call_id = str(ev.get("call_id") or "")
        record = self._calls.get(call_id)
        if record is None:
            return
        reason = str(ev.get("reason") or "ended")
        await self._finalize_call(record, status="ended", reason=reason)

    async def _handle_card_action(self, action: CardAction) -> None:
        entry = {
            "action_id": action.action_id,
            "call_id": action.call_id,
            "message_id": action.message_id,
            "thread_id": action.thread_id,
            "ts": _utc_now(),
        }
        record = self._calls.get(action.call_id) if action.call_id else None
        if record is not None:
            record.card_actions.append(entry)
            if record.live_handle is not None:
                try:
                    await self._context_injector(
                        record,
                        f"[User tapped card button '{action.action_id}']",
                        True,
                    )
                except Exception:
                    pass
        self._emit_event({"type": "card_action", **entry})

    async def _cleanup_prejoin(self, record: CallRecord) -> None:
        task = record.prejoin_task
        record.prejoin_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        else:
            try:
                peer = task.result()
                if peer is not None and peer is not record.peer:
                    await peer.leave()
            except Exception:
                pass

    async def _finalize_call(
        self,
        record: CallRecord,
        *,
        status: str,
        reason: str | None = None,
        error: str | None = None,
    ) -> None:
        already_terminal = record.status in ("ended", "error")
        if record.ring_timeout_task is not None and not record.ring_timeout_task.done():
            record.ring_timeout_task.cancel()
        if error:
            record.error = error
        if not already_terminal:
            record.status = status
            record.end_reason = reason or record.end_reason
            record.ended_at = _utc_now()
        record.live_handle = None
        record.ended_event.set()
        if not record.answered_event.is_set():
            record.answered_event.set()
        if record.status in ("ended", "error") and record.peer is None:
            await self._cleanup_prejoin(record)
        if not already_terminal:
            self._emit_event(
                {
                    "type": "call_ended",
                    "call_id": record.call_id,
                    "status": record.status,
                    "reason": record.end_reason,
                    "error": record.error,
                }
            )
        self._schedule_idle_disconnect()

    async def _run_call_bridge(self, record: CallRecord) -> None:
        bot = self._bot
        if bot is None:
            return
        peer = None
        if record.prejoin_task is not None:
            try:
                peer = await record.prejoin_task
            except Exception:
                peer = None
            record.prejoin_task = None

        try:
            if peer is None or getattr(peer, "_closed", True):
                peer = await bot.join_webrtc(record.call_id)
            record.peer = peer

            async def on_session_ready(live_handle: Any) -> None:
                record.live_handle = live_handle
                if record.pending_injections:
                    queued = list(record.pending_injections)
                    record.pending_injections.clear()
                    for text, speak_now in queued:
                        try:
                            await self._context_injector(record, text, speak_now)
                        except Exception as exc:
                            self._log(f"failed to flush queued context on {record.call_id}: {exc}")

            async def on_transcript(role: str, text: str) -> None:
                turn = {"role": role, "text": text, "ts": _utc_hms()}
                record.transcript.append(turn)
                if role == "bot" and record.hangup_requested:
                    record.goodbye_turn_done.set()
                self._emit_event(
                    {
                        "type": "transcript",
                        "call_id": record.call_id,
                        "index": len(record.transcript) - 1,
                        "role": role,
                        "text": text,
                    }
                )

            async def on_tool_call(fc: Any, _live: Any) -> dict[str, Any] | None:
                return await self._handle_voice_tool_call(record, fc)

            await self._bridge_runner(
                self,
                record,
                peer,
                on_tool_call,
                on_session_ready,
                on_transcript,
            )
            await self._finalize_call(record, status="ended", reason=record.end_reason or "completed")
        except asyncio.CancelledError:
            await self._finalize_call(record, status="ended", reason=record.end_reason or "cancelled")
            raise
        except Exception as exc:
            self._log(f"bridge error on {record.call_id}: {exc}")
            await self._finalize_call(record, status="error", reason="bridge_error", error=str(exc))
        finally:
            record.live_handle = None
            if record.peer is not None:
                try:
                    await record.peer.leave()
                except Exception:
                    pass
                record.peer = None

    async def _handle_voice_tool_call(self, record: CallRecord, fc: Any) -> dict[str, Any]:
        name = str(getattr(fc, "name", "") or "")
        args = dict(getattr(fc, "args", None) or {})
        self._log(f"voice tool {name} on {record.call_id}")

        if name == "save_notes":
            entry = {**args, "ts": _utc_now()}
            record.notes.append(entry)
            self._emit_event({"type": "notes_saved", "call_id": record.call_id, "notes": entry})
            return {"status": "saved", "message": "Notes saved for the coding agent."}

        if name == "record_decision":
            entry = {**args, "ts": _utc_now()}
            record.decisions.append(entry)
            self._emit_event(
                {"type": "decision_recorded", "call_id": record.call_id, "decision": entry}
            )
            return {
                "status": "recorded",
                "decision_count": len(record.decisions),
                "message": "Decision recorded. Continue to the next branch or wrap up.",
            }

        if name == "save_summary":
            record.summary = {**args, "ts": _utc_now()}
            self._emit_event(
                {"type": "notes_saved", "call_id": record.call_id, "summary": record.summary}
            )
            return {
                "status": "saved",
                "message": "Summary saved. Call hang_up and say a brief goodbye.",
            }

        if name == "ask_coding_agent":
            question = str(args.get("question") or "").strip()
            qid = f"q_{uuid.uuid4().hex[:8]}"
            entry = {
                "question_id": qid,
                "question": question,
                "answered": False,
                "ts": _utc_now(),
            }
            record.pending_questions.append(entry)
            self._emit_event(
                {
                    "type": "needs_info",
                    "call_id": record.call_id,
                    "question_id": qid,
                    "question": question,
                }
            )
            return {
                "status": "requested",
                "question_id": qid,
                "message": (
                    "Question forwarded to the coding agent. Let the user know you're checking "
                    "and continue naturally — the answer will be injected shortly."
                ),
            }

        if name == "hang_up":
            reason = str(args.get("reason") or "completed")
            if not record.hangup_requested:
                record.hangup_requested = True
                record.goodbye_turn_done.clear()
                record.end_reason = reason

                async def _graceful_hangup() -> None:
                    await self._wait_for_audio_playout(record)
                    await self._terminate_call_session(record, reason=reason)

                asyncio.create_task(_graceful_hangup())
            return {
                "status": "hanging_up",
                "message": "Say a brief 1-sentence goodbye now; the call will disconnect right after you finish speaking.",
            }

        return {"status": "unknown_tool", "name": name}

    async def _wait_for_audio_playout(
        self,
        record: CallRecord,
        *,
        turn_timeout_s: float = 8.0,
        drain_timeout_s: float = 12.0,
        tail_delay_s: float = 1.0,
    ) -> None:
        """Wait for the closing bot utterance + WebRTC playout buffer + network tail before hangup."""
        try:
            await asyncio.wait_for(record.goodbye_turn_done.wait(), timeout=turn_timeout_s)
        except asyncio.TimeoutError:
            pass

        loop = asyncio.get_running_loop()
        drain_deadline = loop.time() + drain_timeout_s
        while loop.time() < drain_deadline:
            peer = record.peer
            track = getattr(peer, "audio_track", None) if peer is not None else None
            buffered_ms = getattr(track, "buffered_ms", 0.0) if track is not None else 0.0
            if buffered_ms <= 0.0:
                break
            await asyncio.sleep(0.1)

        if tail_delay_s > 0:
            await asyncio.sleep(tail_delay_s)

    async def _terminate_call_session(self, record: CallRecord, *, reason: str = "completed") -> None:
        record.end_reason = reason
        if record.peer is not None:
            try:
                await record.peer.leave()
            except Exception:
                pass
        await self._cleanup_prejoin(record)
        if self._bot is not None and self._bot.connected:
            try:
                await self._bot.end_call(record.call_id, reason=reason)
            except Exception:
                pass
        await self._finalize_call(record, status="ended", reason=reason)

    # -----------------------------------------------------------------------
    # MCP Tool Implementations
    # -----------------------------------------------------------------------

    async def tool_start_call(self, args: dict[str, Any]) -> dict[str, Any]:
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ValueError("topic is required")

        mode = str(args.get("mode") or "checkin").strip().lower()
        if mode not in ("checkin", "alert", "grill", "custom"):
            raise ValueError("mode must be one of: checkin, alert, grill, custom")

        brief = str(args.get("brief") or "").strip()
        system_prompt = args.get("system_prompt")
        greeting = args.get("greeting")
        call_bot_name = str(args.get("bot_name") or "").strip() or self.bot_name
        wait_for_answer = bool(args.get("wait_for_answer", False))
        ring_timeout = max(5.0, min(120.0, float(args.get("ring_timeout_seconds", 45))))

        provider = self._resolve_provider()
        bot = await self.ensure_connected()

        kind = "alert" if mode == "alert" else "conversation"
        ring_resp = await bot.ring(kind=kind)
        call_id = str(ring_resp.get("call_id") or "")
        if not call_id:
            raise RuntimeError(f"Octophone did not return a call_id: {ring_resp}")

        record = CallRecord(
            call_id=call_id,
            direction="outbound",
            topic=topic,
            brief=brief,
            mode=mode,
            provider=provider,
            bot_name=call_bot_name,
            system_prompt=str(system_prompt) if system_prompt else None,
            greeting=str(greeting) if greeting else None,
            status="ringing",
        )
        self._register_call(record)

        # Pre-warm WebRTC while ringing so audio is live the moment the user taps Answer
        async def _prejoin() -> Any:
            try:
                return await bot.join_webrtc(call_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._log(f"prejoin failed on {call_id}: {exc}")
                return None

        record.prejoin_task = asyncio.create_task(_prejoin())

        async def _ring_watchdog() -> None:
            await asyncio.sleep(ring_timeout)
            if record.status == "ringing":
                self._log(f"call {call_id} timed out without answer")
                await self._terminate_call_session(record, reason="timeout")

        record.ring_timeout_task = asyncio.create_task(_ring_watchdog())

        if wait_for_answer:
            wait_limit = min(ring_timeout + 1.0, MAX_WAIT_SECONDS)
            try:
                await asyncio.wait_for(record.answered_event.wait(), timeout=wait_limit)
            except asyncio.TimeoutError:
                pass

        return {
            "call_id": record.call_id,
            "status": record.status,
            "topic": record.topic,
            "mode": record.mode,
            "provider": record.provider,
            "bot_name": record.bot_name,
            "end_reason": record.end_reason,
        }

    async def tool_inject_context(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text") or "").strip()
        if not text:
            raise ValueError("text is required")

        call_id = args.get("call_id")
        speak_now = bool(args.get("speak_now", True))
        question_id = args.get("question_id")

        record = self._resolve_call(str(call_id) if call_id else None, active_only=True)
        if record is None:
            raise RuntimeError("No active or ringing call found to inject context into.")

        if question_id:
            for q in record.pending_questions:
                if q.get("question_id") == question_id:
                    q["answered"] = True
                    q["answer"] = text
        elif record.pending_questions:
            # Mark oldest unanswered question answered when context is injected directly
            for q in record.pending_questions:
                if not q.get("answered"):
                    q["answered"] = True
                    q["answer"] = text
                    break

        record.injected_context.append({"text": text, "speak_now": speak_now, "ts": _utc_now()})

        if record.live_handle is not None:
            await self._context_injector(record, text, speak_now)
            delivered = "live"
        else:
            record.pending_injections.append((text, speak_now))
            delivered = "queued"

        return {
            "ok": True,
            "call_id": record.call_id,
            "status": record.status,
            "delivered": delivered,
            "speak_now": speak_now,
        }

    async def tool_get_call(self, args: dict[str, Any]) -> dict[str, Any]:
        call_id = args.get("call_id")
        since_index = int(args.get("since_index", 0) or 0)
        record = self._resolve_call(str(call_id) if call_id else None)
        if record is None:
            return {"found": False, "call": None}
        return {"found": True, "call": record.to_detail(since_index=since_index)}

    async def tool_wait_for_call_event(self, args: dict[str, Any]) -> dict[str, Any]:
        call_id = str(args["call_id"]) if args.get("call_id") else None
        timeout_s = max(1.0, min(MAX_WAIT_SECONDS, float(args.get("timeout_seconds", 30))))
        raw_events = args.get("events")
        allowed_types = (
            {str(t) for t in raw_events if t} if isinstance(raw_events, list) and raw_events else None
        )

        def _matches(ev: dict[str, Any]) -> bool:
            if call_id and ev.get("call_id") != call_id:
                return False
            if allowed_types is not None and ev.get("type") not in allowed_types:
                return False
            return True

        # Check buffered events first
        for idx, buffered in enumerate(list(self._events)):
            if _matches(buffered):
                del self._events[idx]
                rec = self._resolve_call(buffered.get("call_id") or call_id)
                return {
                    "event": buffered,
                    "call": rec.to_detail() if rec is not None else None,
                }

        # If filtering on a call that already ended, return immediately
        if call_id:
            existing = self._calls.get(call_id)
            if existing is not None and existing.status in ("ended", "error"):
                return {
                    "event": {
                        "type": "call_ended",
                        "call_id": call_id,
                        "status": existing.status,
                        "reason": existing.end_reason,
                        "error": existing.error,
                    },
                    "call": existing.to_detail(),
                }

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        waiter = _EventWaiter(filter_fn=_matches, future=fut)
        self._waiters.append(waiter)
        try:
            event = await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            event = {"type": "timeout", "call_id": call_id}

        rec = self._resolve_call(event.get("call_id") or call_id)
        return {
            "event": event,
            "call": rec.to_detail() if rec is not None else None,
        }

    async def tool_send_card(self, args: dict[str, Any]) -> dict[str, Any]:
        title = str(args.get("title") or "").strip()
        if not title:
            raise ValueError("title is required")
        body = str(args.get("body") or "")
        actions = normalize_card_actions(args.get("actions"))
        requested_call_id = str(args["call_id"]) if args.get("call_id") else None
        active = self._resolve_call(requested_call_id, active_only=True)
        target_call_id = requested_call_id or (active.call_id if active is not None else None)

        bot = await self.ensure_connected()
        await bot.send_card(title=title, body=body, actions=actions, call_id=target_call_id)
        if not self._has_active_calls():
            self._schedule_idle_disconnect()
        return {
            "ok": True,
            "call_id": target_call_id,
            "title": title,
            "actions": actions,
        }

    async def tool_end_call(self, args: dict[str, Any]) -> dict[str, Any]:
        call_id = str(args["call_id"]) if args.get("call_id") else None
        closing_note = str(args.get("closing_note") or "").strip()
        reason = str(args.get("reason") or "completed").strip() or "completed"

        record = self._resolve_call(call_id, active_only=True)
        if record is None:
            existing = self._resolve_call(call_id)
            if existing is not None:
                return {"ok": True, "call_id": existing.call_id, "status": existing.status}
            raise RuntimeError("No active or ringing call found.")

        if closing_note and record.live_handle is not None:
            try:
                record.hangup_requested = True
                record.goodbye_turn_done.clear()
                await self._context_injector(
                    record,
                    f"[Wrap up now — say this briefly and end the call]: {closing_note}",
                    True,
                )
                await self._wait_for_audio_playout(record)
            except Exception:
                pass

        await self._terminate_call_session(record, reason=reason)
        return {
            "ok": True,
            "call_id": record.call_id,
            "status": record.status,
            "end_reason": record.end_reason,
            "call": record.to_detail(),
        }

    async def tool_list_calls(self) -> dict[str, Any]:
        calls = [
            self._calls[cid].to_summary()
            for cid in self._call_order
            if cid in self._calls
        ]
        return {
            "connected": bool(self._bot and self._bot.connected),
            "calls": calls,
        }

    async def tool_send_message(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text") or "")
        card = args.get("card")
        if not text.strip() and not card:
            raise ValueError("text or card is required")
        call_id = str(args["call_id"]) if args.get("call_id") else None
        bot = await self.ensure_connected()
        await bot.send_message(text, card=card, call_id=call_id)
        if not self._has_active_calls():
            self._schedule_idle_disconnect()
        return {"ok": True, "call_id": call_id}

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        try:
            if name == "start_call":
                payload = await self.tool_start_call(args)
            elif name == "inject_context":
                payload = await self.tool_inject_context(args)
            elif name == "get_call":
                payload = await self.tool_get_call(args)
            elif name == "wait_for_call_event":
                payload = await self.tool_wait_for_call_event(args)
            elif name == "send_card":
                payload = await self.tool_send_card(args)
            elif name == "end_call":
                payload = await self.tool_end_call(args)
            elif name == "list_calls":
                payload = await self.tool_list_calls()
            elif name == "send_message":
                payload = await self.tool_send_message(args)
            else:
                return _tool_error(f"Unknown tool: {name}")
            return _tool_ok(payload)
        except Exception as exc:
            return _tool_error(str(exc))

    # -----------------------------------------------------------------------
    # JSON-RPC 2.0 MCP Protocol Handler
    # -----------------------------------------------------------------------

    async def handle_rpc(
        self,
        msg: dict[str, Any],
        *,
        default_bot_name: str | None = None,
    ) -> dict[str, Any] | None:
        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no id and expect no response.
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                requested_version = str(params.get("protocolVersion") or "")
                negotiated = (
                    requested_version
                    if requested_version in SUPPORTED_PROTOCOL_VERSIONS
                    else PROTOCOL_VERSION
                )
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": negotiated,
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO,
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
            if method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = dict(params.get("arguments") or {})
                if (
                    tool_name == "start_call"
                    and default_bot_name
                    and not str(tool_args.get("bot_name") or "").strip()
                ):
                    tool_args["bot_name"] = default_bot_name
                result = await self.call_tool(tool_name, tool_args)
                return {"jsonrpc": "2.0", "id": msg_id, "result": result}
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    async def close(self) -> None:
        self._closed = True
        self._cancel_idle_disconnect()
        for waiter in list(self._waiters):
            if not waiter.future.done():
                waiter.future.set_result({"type": "shutdown"})
        self._waiters.clear()

        for record in list(self._calls.values()):
            if record.status in ("ringing", "active"):
                await self._terminate_call_session(record, reason="shutdown")
            if record.bridge_task is not None and not record.bridge_task.done():
                record.bridge_task.cancel()

        if self._bot is not None:
            try:
                await self._bot.close()
            except Exception:
                pass
            self._bot = None

    async def serve_stdio(
        self,
        *,
        stdin: Any = None,
        stdout: Any = None,
    ) -> int:
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        write_lock = asyncio.Lock()
        in_flight: set[asyncio.Task[Any]] = set()
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass

        async def _send(payload: dict[str, Any]) -> None:
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            async with write_lock:
                out_stream.write(line)
                out_stream.flush()

        async def _dispatch_line(raw: str) -> None:
            trimmed = raw.strip()
            if not trimmed:
                return
            try:
                msg = json.loads(trimmed)
            except json.JSONDecodeError:
                return
            if not isinstance(msg, dict):
                return
            resp = await self.handle_rpc(msg)
            if resp is not None:
                await _send(resp)

        try:
            while not stop_event.is_set():
                read_task = asyncio.create_task(asyncio.to_thread(in_stream.readline))
                stop_task = asyncio.create_task(stop_event.wait())
                done, pending = await asyncio.wait(
                    {read_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if stop_task in done:
                    break
                line = read_task.result()
                if not line:
                    break
                task = asyncio.create_task(_dispatch_line(line))
                in_flight.add(task)
                task.add_done_callback(in_flight.discard)

            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
        finally:
            await self.close()

        return 0


def _tool_ok(payload: Any) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _mask_token(token: str) -> str:
    if not token:
        return "(none)"
    if len(token) <= 12:
        return token[:4] + "…"
    return f"{token[:10]}…{token[-4:]}"


def parse_bot_specs(raw_specs: list[str] | None) -> dict[str, str]:
    """Parse repeatable `--bot name=op_bot_...` CLI specs into `{name: token}`."""
    bots: dict[str, str] = {}
    for spec in raw_specs or []:
        if "=" not in spec:
            raise ValueError(f"Invalid --bot value {spec!r}; expected NAME=TOKEN.")
        name, token = spec.split("=", 1)
        name = name.strip()
        token = token.strip()
        if not name or not token:
            raise ValueError(f"Invalid --bot value {spec!r}; both NAME and TOKEN must be non-empty.")
        bots[name] = token
    return bots


def _available_providers() -> list[str]:
    providers = ["openai"]
    if importlib.util.find_spec("google.genai") is not None:
        providers.append("gemini")
    return providers


def default_state_dir() -> Path:
    env_dir = (os.environ.get("OCTOPHONE_STATE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".octophone"


def _atomic_write_json_0600(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    raw = json.dumps(payload, indent=2)
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw.encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(tmp, path)


class MCPTokenRouter:
    """
    Multiplexes multiple MCP clients and multiple Octophone bot tokens over one
    local process:
      * Clients using the SAME `(token, url)` share ONE `OctophoneMCPServer`
        (single `/bot/v1` WebSocket, shared live calls, zero `4001` conflicts).
      * Clients using DIFFERENT tokens (or URLs) get isolated servers and
        separate `/bot/v1` connections.
    """

    def __init__(
        self,
        *,
        default_token: str | None = None,
        named_bots: dict[str, str] | None = None,
        url: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        bot_name: str | None = None,
        video: bool = False,
        quiet: bool = False,
        server_factory: Callable[[str, str | None], OctophoneMCPServer] | None = None,
    ) -> None:
        self.default_token = (
            default_token if default_token is not None else (os.environ.get("OCTOPHONE_TOKEN") or "")
        ).strip()
        self.named_bots: dict[str, str] = dict(named_bots or {})
        self.url = url or os.environ.get("OCTOPHONE_URL") or DEFAULT_URL
        self.provider = provider
        self.model = model
        self.voice = voice
        self.bot_name = bot_name
        self.video = video
        self.quiet = quiet
        self._server_factory = server_factory

        self._servers: dict[tuple[str, str], OctophoneMCPServer] = {}
        self._sessions: dict[str, tuple[str, str]] = {}  # Mcp-Session-Id -> (token, url)

    def _log(self, msg: str) -> None:
        if not self.quiet:
            print(f"[octophone-mcp] {msg}", file=sys.stderr, flush=True)

    def resolve_request_token(
        self,
        *,
        headers: dict[str, str],
        path: str,
        query: dict[str, list[str]],
        session_id: str | None = None,
    ) -> tuple[str, str | None]:
        """Resolve `(bot_token, bot_name_hint)` from headers, path, query, session, or default."""
        explicit_bot_name = (headers.get("x-octophone-bot-name") or "").strip() or None

        auth = (headers.get("authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            if tok:
                return tok, explicit_bot_name

        x_tok = (headers.get("x-octophone-token") or "").strip()
        if x_tok:
            return x_tok, explicit_bot_name

        # Route via `/mcp/<bot_name>` or `?bot=<bot_name>`
        route_name: str | None = None
        stripped = path.rstrip("/")
        if stripped.startswith("/mcp/"):
            route_name = stripped[len("/mcp/") :].strip()
        elif "bot" in query and query["bot"]:
            route_name = query["bot"][0].strip()

        if route_name:
            if route_name in self.named_bots:
                return self.named_bots[route_name], explicit_bot_name or route_name
            raise KeyError(f"Unknown bot profile {route_name!r}")

        if "token" in query and query["token"]:
            tok = query["token"][0].strip()
            if tok:
                return tok, explicit_bot_name

        if session_id and session_id in self._sessions:
            return self._sessions[session_id][0], explicit_bot_name

        return self.default_token, explicit_bot_name

    def resolve_request_url(
        self,
        *,
        headers: dict[str, str],
        session_id: str | None = None,
    ) -> str:
        header_url = (headers.get("x-octophone-url") or "").strip()
        if header_url:
            return header_url
        if session_id and session_id in self._sessions:
            return self._sessions[session_id][1]
        return self.url

    def get_server(
        self,
        token: str,
        *,
        url: str | None = None,
        bot_name: str | None = None,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        video: bool | None = None,
    ) -> OctophoneMCPServer:
        tok = token.strip()
        resolved_url = (url or self.url).strip() or DEFAULT_URL
        key = (tok, resolved_url)
        existing = self._servers.get(key)
        if existing is not None:
            if api_key and not existing.api_key:
                existing.api_key = api_key
            if provider and not existing.explicit_provider:
                existing.explicit_provider = provider
            if model and not existing.model:
                existing.model = model
            if voice and not existing.voice:
                existing.voice = voice
            if video is not None and video:
                existing.video = True
            return existing

        if self._server_factory is not None:
            server = self._server_factory(tok, bot_name)
        else:
            server = OctophoneMCPServer(
                token=tok,
                url=resolved_url,
                provider=provider or self.provider,
                api_key=api_key,
                model=model or self.model,
                voice=voice or self.voice,
                bot_name=bot_name or self.bot_name,
                video=bool(video) if video is not None else self.video,
                quiet=self.quiet,
            )
        self._servers[key] = server
        return server

    def create_session(self, token: str, url: str | None = None) -> str:
        session_id = uuid.uuid4().hex
        self._sessions[session_id] = (token.strip(), (url or self.url).strip() or DEFAULT_URL)
        return session_id

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def health_snapshot(self) -> dict[str, Any]:
        bots_info = []
        for (tok, srv_url), srv in self._servers.items():
            active_calls = sum(
                1 for rec in srv._calls.values() if rec.status in ("ringing", "active")
            )
            bots_info.append(
                {
                    "token": _mask_token(tok),
                    "url": srv_url,
                    "bot_name": srv.bot_name,
                    "provider": srv.explicit_provider,
                    "connected": bool(srv._bot and srv._bot.connected),
                    "active_calls": active_calls,
                    "total_calls": len(srv._calls),
                }
            )
        return {
            "ok": True,
            "pid": os.getpid(),
            "providers": _available_providers(),
            "named_bots": sorted(self.named_bots.keys()),
            "sessions": len(self._sessions),
            "bots": bots_info,
        }

    async def close(self) -> None:
        for srv in list(self._servers.values()):
            try:
                await srv.close()
            except Exception:
                pass
        self._servers.clear()
        self._sessions.clear()


_HTTP_REASONS = {
    200: "OK",
    202: "Accepted",
    204: "No Content",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Payload Too Large",
    500: "Internal Server Error",
}
_MAX_HTTP_BODY_BYTES = 2 * 1024 * 1024


class OctophoneMCPHTTPServer:
    """Zero-dependency asyncio Streamable HTTP MCP server (`POST /mcp`, `GET /health`)."""

    def __init__(
        self,
        router: MCPTokenRouter,
        *,
        host: str = DEFAULT_HTTP_HOST,
        port: int = DEFAULT_HTTP_PORT,
        state_file: Path | None = None,
    ) -> None:
        self.router = router
        self.host = host
        self.port = port
        self.state_file = state_file
        self._server: asyncio.AbstractServer | None = None

    @property
    def bound_port(self) -> int:
        if self._server is not None and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
        )
        if self.state_file is not None:
            _atomic_write_json_0600(
                self.state_file,
                {
                    "pid": os.getpid(),
                    "host": self.host,
                    "port": self.bound_port,
                    "providers": _available_providers(),
                    "started_at": _utc_now(),
                },
            )
        self.router._log(
            f"Streamable HTTP MCP listening on http://{self.host}:{self.bound_port}/mcp"
        )

    async def stop(self) -> None:
        if self.state_file is not None:
            try:
                if self.state_file.is_file():
                    data = json.loads(self.state_file.read_text(encoding="utf-8"))
                    if data.get("pid") == os.getpid():
                        self.state_file.unlink(missing_ok=True)
            except Exception:
                pass
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        await self.router.close()

    async def serve_forever(self) -> int:
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass

        await self.start()
        try:
            await stop_event.wait()
        finally:
            await self.stop()
        return 0

    async def _write_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        *,
        body: bytes = b"",
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        reason = _HTTP_REASONS.get(status, "OK")
        lines = [f"HTTP/1.1 {status} {reason}"]
        if content_type is not None:
            lines.append(f"Content-Type: {content_type}")
        lines.append(f"Content-Length: {len(body)}")
        lines.append("Connection: close")
        for k, v in (extra_headers or {}).items():
            lines.append(f"{k}: {v}")
        raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
        writer.write(raw)
        await writer.drain()

    async def _read_chunked_body(self, reader: asyncio.StreamReader) -> bytes:
        buf = bytearray()
        while True:
            size_line = await reader.readline()
            if not size_line:
                break
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size == 0:
                # Consume trailing CRLF / trailer headers
                while True:
                    trailer = await reader.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            if len(buf) + chunk_size > _MAX_HTTP_BODY_BYTES:
                raise OverflowError("Request body too large")
            chunk = await reader.readexactly(chunk_size)
            buf.extend(chunk)
            await reader.readline()
        return bytes(buf)

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=15.0)
            if not req_line:
                return
            parts = req_line.decode("iso-8859-1").strip().split(" ")
            if len(parts) < 2:
                await self._write_response(writer, 400)
                return
            method, target = parts[0].upper(), parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=15.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("iso-8859-1").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            body = b""
            te = headers.get("transfer-encoding", "").lower()
            if "chunked" in te:
                try:
                    body = await asyncio.wait_for(self._read_chunked_body(reader), timeout=15.0)
                except OverflowError:
                    await self._write_response(writer, 413)
                    return
            elif "content-length" in headers:
                try:
                    length = int(headers["content-length"])
                except ValueError:
                    await self._write_response(writer, 400)
                    return
                if length > _MAX_HTTP_BODY_BYTES:
                    await self._write_response(writer, 413)
                    return
                if length > 0:
                    body = await asyncio.wait_for(reader.readexactly(length), timeout=15.0)

            parsed = urlsplit(target)
            path = parsed.path or "/"
            query = parse_qs(parsed.query, keep_blank_values=False)

            if path == "/health" and method == "GET":
                payload = json.dumps(self.router.health_snapshot()).encode("utf-8")
                await self._write_response(
                    writer, 200, body=payload, content_type="application/json"
                )
                return

            if not (path == "/mcp" or path.startswith("/mcp/")):
                await self._write_response(
                    writer,
                    404,
                    body=json.dumps({"error": "not_found"}).encode("utf-8"),
                    content_type="application/json",
                )
                return

            if method == "GET":
                await self._write_response(
                    writer,
                    405,
                    extra_headers={"Allow": "POST, DELETE"},
                )
                return

            if method == "DELETE":
                sid = headers.get("mcp-session-id")
                if sid:
                    self.router.delete_session(sid)
                await self._write_response(writer, 204)
                return

            if method != "POST":
                await self._write_response(
                    writer,
                    405,
                    extra_headers={"Allow": "POST, DELETE"},
                )
                return

            session_id = headers.get("mcp-session-id") or None
            try:
                token, bot_name_hint = self.router.resolve_request_token(
                    headers=headers,
                    path=path,
                    query=query,
                    session_id=session_id,
                )
            except KeyError as exc:
                await self._write_response(
                    writer,
                    404,
                    body=json.dumps({"error": str(exc)}).encode("utf-8"),
                    content_type="application/json",
                )
                return

            try:
                rpc_payload = json.loads(body.decode("utf-8"))
            except Exception:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                await self._write_response(
                    writer,
                    400,
                    body=json.dumps(err).encode("utf-8"),
                    content_type="application/json",
                )
                return

            req_url = self.router.resolve_request_url(headers=headers, session_id=session_id)
            req_provider = (headers.get("x-octophone-provider") or "").strip().lower() or None
            req_api_key = (headers.get("x-octophone-api-key") or "").strip() or None
            req_model = (headers.get("x-octophone-model") or "").strip() or None
            req_voice = (headers.get("x-octophone-voice") or "").strip() or None
            raw_video = (headers.get("x-octophone-video") or "").strip().lower()
            req_video = True if raw_video in ("1", "true", "yes") else None

            server = self.router.get_server(
                token,
                url=req_url,
                bot_name=bot_name_hint,
                provider=req_provider,
                api_key=req_api_key,
                model=req_model,
                voice=req_voice,
                video=req_video,
            )
            resp_headers: dict[str, str] = {}

            if isinstance(rpc_payload, list):
                responses = []
                for item in rpc_payload:
                    if not isinstance(item, dict):
                        continue
                    if item.get("method") == "initialize" and not session_id:
                        session_id = self.router.create_session(token, url=req_url)
                    res = await server.handle_rpc(item, default_bot_name=bot_name_hint)
                    if res is not None:
                        responses.append(res)
                if session_id:
                    resp_headers["Mcp-Session-Id"] = session_id
                if not responses:
                    await self._write_response(writer, 202, extra_headers=resp_headers)
                else:
                    await self._write_response(
                        writer,
                        200,
                        body=json.dumps(responses, ensure_ascii=False).encode("utf-8"),
                        content_type="application/json",
                        extra_headers=resp_headers,
                    )
                return

            if not isinstance(rpc_payload, dict):
                await self._write_response(writer, 400)
                return

            if rpc_payload.get("method") == "initialize":
                session_id = self.router.create_session(token, url=req_url)

            if session_id:
                resp_headers["Mcp-Session-Id"] = session_id

            res = await server.handle_rpc(rpc_payload, default_bot_name=bot_name_hint)
            if res is None:
                await self._write_response(writer, 202, extra_headers=resp_headers)
            else:
                await self._write_response(
                    writer,
                    200,
                    body=json.dumps(res, ensure_ascii=False).encode("utf-8"),
                    content_type="application/json",
                    extra_headers=resp_headers,
                )
        except asyncio.TimeoutError:
            pass
        except Exception as exc:
            try:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32000, "message": str(exc)},
                }
                await self._write_response(
                    writer,
                    500,
                    body=json.dumps(err).encode("utf-8"),
                    content_type="application/json",
                )
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Auto-Spawning Local Daemon + Stdio-to-HTTP Proxy
# ---------------------------------------------------------------------------


async def _http_exchange(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    timeout: float = 65.0,
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5.0)
    try:
        req_headers = {
            "Host": f"{host}:{port}",
            "Content-Length": str(len(body)),
            "Connection": "close",
        }
        if body:
            req_headers.setdefault("Content-Type", "application/json")
        req_headers.update(headers or {})
        lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in req_headers.items()]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            raise ConnectionError("Empty HTTP response from local MCP daemon")
        parts = status_line.decode("iso-8859-1").strip().split(" ")
        status_code = int(parts[1]) if len(parts) >= 2 else 500

        resp_headers: dict[str, str] = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not line or line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("iso-8859-1").strip()
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        resp_body = await asyncio.wait_for(reader.read(), timeout=timeout)
        return status_code, resp_headers, resp_body
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


async def probe_http_daemon(
    host: str, port: int, *, timeout: float = 1.5
) -> dict[str, Any] | None:
    try:
        status, _hdrs, raw = await _http_exchange(host, port, "GET", "/health", timeout=timeout)
        if status == 200:
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and data.get("ok") is True:
                return data
    except Exception:
        pass
    return None


def _read_state_file(state_file: Path) -> tuple[str, int] | None:
    try:
        if not state_file.is_file():
            return None
        data = json.loads(state_file.read_text(encoding="utf-8"))
        host = str(data.get("host") or DEFAULT_HTTP_HOST)
        port = int(data.get("port") or 0)
        if port > 0:
            return host, port
    except Exception:
        pass
    return None


def _acquire_lock(lock_path: Path) -> Any:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(lock_path, "a+", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
    except Exception:
        pass
    return fp


def _release_lock(fp: Any) -> None:
    if fp is None:
        return
    try:
        import fcntl

        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fp.close()
    except Exception:
        pass


async def ensure_http_daemon(
    *,
    state_dir: Path | None = None,
    required_provider: str | None = None,
    spawn_timeout: float = 10.0,
) -> tuple[str, int]:
    """
    Find a healthy shared local Octophone HTTP MCP daemon via `<state_dir>/mcp-daemon.json`,
    or spawn a detached one on an ephemeral localhost port (`--port 0`).
    """
    base_dir = state_dir or default_state_dir()
    state_file = base_dir / "mcp-daemon.json"
    lock_file = base_dir / "mcp-daemon.lock"
    log_file = base_dir / "mcp-daemon.log"

    def _supports_provider(health: dict[str, Any]) -> bool:
        if not required_provider:
            return True
        providers = health.get("providers")
        if not isinstance(providers, list):
            return True
        return required_provider in providers

    # Fast path without lock
    existing = _read_state_file(state_file)
    if existing is not None:
        health = await probe_http_daemon(existing[0], existing[1])
        if health is not None:
            if not _supports_provider(health):
                raise RuntimeError(
                    f"Shared daemon does not have provider '{required_provider}' installed"
                )
            return existing

    # Slow path: serialize spawn across concurrent editor windows
    lock_fp = await asyncio.to_thread(_acquire_lock, lock_file)
    try:
        existing = _read_state_file(state_file)
        if existing is not None:
            health = await probe_http_daemon(existing[0], existing[1])
            if health is not None:
                if not _supports_provider(health):
                    raise RuntimeError(
                        f"Shared daemon does not have provider '{required_provider}' installed"
                    )
                return existing

        # Clear stale state file before spawning fresh daemon
        state_file.unlink(missing_ok=True)
        base_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "octophone",
            "mcp",
            "--http",
            "--host",
            DEFAULT_HTTP_HOST,
            "--port",
            "0",
            "--state-file",
            str(state_file),
        ]
        err_log = open(log_file, "a", encoding="utf-8")
        try:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err_log,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            err_log.close()

        deadline = asyncio.get_running_loop().time() + spawn_timeout
        while asyncio.get_running_loop().time() < deadline:
            candidate = _read_state_file(state_file)
            if candidate is not None:
                health = await probe_http_daemon(candidate[0], candidate[1], timeout=1.0)
                if health is not None:
                    if not _supports_provider(health):
                        raise RuntimeError(
                            f"Spawned daemon does not support provider '{required_provider}'"
                        )
                    return candidate
            await asyncio.sleep(0.05)

        raise TimeoutError(f"Timed out waiting for local Octophone MCP daemon ({state_file})")
    finally:
        await asyncio.to_thread(_release_lock, lock_fp)


class StdioHTTPProxy:
    """
    Stdio JSON-RPC 2.0 proxy that forwards MCP requests to the shared auto-spawned
    localhost HTTP daemon, passing per-client token, URL, provider, and API key headers.
    """

    def __init__(
        self,
        *,
        token: str | None = None,
        url: str | None = None,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        bot_name: str | None = None,
        video: bool = False,
        quiet: bool = False,
        state_dir: Path | None = None,
    ) -> None:
        self.token = (token if token is not None else (os.environ.get("OCTOPHONE_TOKEN") or "")).strip()
        self.url = (url if url is not None else (os.environ.get("OCTOPHONE_URL") or "")).strip() or DEFAULT_URL
        self.provider = provider or self._detect_provider()
        self.api_key = api_key or self._detect_api_key(self.provider)
        self.model = model
        self.voice = voice
        self.bot_name = bot_name or os.environ.get("OCTOPHONE_MCP_BOT_NAME") or None
        self.video = video
        self.quiet = quiet
        self.state_dir = state_dir or default_state_dir()

        self._host: str | None = None
        self._port: int | None = None
        self._session_id: str | None = None

    @staticmethod
    def _detect_provider() -> str | None:
        try:
            return resolve_provider(None)
        except ValueError:
            return None

    @staticmethod
    def _detect_api_key(provider: str | None) -> str | None:
        if provider == "gemini":
            return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if provider == "openai":
            return os.environ.get("OPENAI_API_KEY")
        return (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        )

    def _log(self, msg: str) -> None:
        if not self.quiet:
            print(f"[octophone-mcp] {msg}", file=sys.stderr, flush=True)

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.url:
            headers["X-Octophone-Url"] = self.url
        if self.provider:
            headers["X-Octophone-Provider"] = self.provider
        if self.api_key:
            headers["X-Octophone-Api-Key"] = self.api_key
        if self.model:
            headers["X-Octophone-Model"] = self.model
        if self.voice:
            headers["X-Octophone-Voice"] = self.voice
        if self.bot_name:
            headers["X-Octophone-Bot-Name"] = self.bot_name
        if self.video:
            headers["X-Octophone-Video"] = "1"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _ensure_endpoint(self) -> tuple[str, int]:
        if self._host is not None and self._port is not None:
            return self._host, self._port
        host, port = await ensure_http_daemon(
            state_dir=self.state_dir,
            required_provider=self.provider,
        )
        self._host, self._port = host, port
        return host, port

    async def _forward_rpc(self, raw_json: bytes) -> bytes | None:
        for attempt in range(2):
            host, port = await self._ensure_endpoint()
            try:
                status, resp_headers, resp_body = await _http_exchange(
                    host,
                    port,
                    "POST",
                    "/mcp",
                    headers=self._build_headers(),
                    body=raw_json,
                )
                sid = resp_headers.get("mcp-session-id")
                if sid:
                    self._session_id = sid
                if status == 202 or not resp_body.strip():
                    return None
                return resp_body
            except (ConnectionError, OSError):
                self._host = None
                self._port = None
                if attempt == 1:
                    raise
        return None

    async def serve_stdio(self, *, stdin: Any = None, stdout: Any = None) -> int:
        # Ensure shared daemon is ready; fall back to standalone in-process stdio if unavailable.
        try:
            await self._ensure_endpoint()
        except Exception as exc:
            self._log(f"shared daemon unavailable ({exc}); running standalone stdio")
            standalone = OctophoneMCPServer(
                token=self.token,
                url=self.url,
                provider=self.provider,
                api_key=self.api_key,
                model=self.model,
                voice=self.voice,
                bot_name=self.bot_name,
                video=self.video,
                quiet=self.quiet,
            )
            return await standalone.serve_stdio(stdin=stdin, stdout=stdout)

        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        write_lock = asyncio.Lock()
        in_flight: set[asyncio.Task[Any]] = set()
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass

        async def _dispatch_line(raw: str) -> None:
            trimmed = raw.strip()
            if not trimmed:
                return
            try:
                msg = json.loads(trimmed)
            except json.JSONDecodeError:
                return
            if not isinstance(msg, (dict, list)):
                return
            try:
                resp_bytes = await self._forward_rpc(trimmed.encode("utf-8"))
            except Exception as exc:
                if isinstance(msg, dict) and msg.get("id") is not None:
                    err = {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "error": {"code": -32000, "message": str(exc)},
                    }
                    resp_bytes = json.dumps(err, ensure_ascii=False).encode("utf-8")
                else:
                    return
            if resp_bytes:
                line = resp_bytes.decode("utf-8").strip() + "\n"
                async with write_lock:
                    out_stream.write(line)
                    out_stream.flush()

        try:
            while not stop_event.is_set():
                read_task = asyncio.create_task(asyncio.to_thread(in_stream.readline))
                stop_task = asyncio.create_task(stop_event.wait())
                done, pending = await asyncio.wait(
                    {read_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if stop_task in done:
                    break
                line = read_task.result()
                if not line:
                    break
                task = asyncio.create_task(_dispatch_line(line))
                in_flight.add(task)
                task.add_done_callback(in_flight.discard)

            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
        finally:
            if self._session_id and self._host and self._port:
                try:
                    await _http_exchange(
                        self._host,
                        self._port,
                        "DELETE",
                        "/mcp",
                        headers={"Mcp-Session-Id": self._session_id},
                        timeout=2.0,
                    )
                except Exception:
                    pass

        return 0


__all__ = [
    "CallRecord",
    "DEFAULT_HTTP_HOST",
    "DEFAULT_HTTP_PORT",
    "MCPTokenRouter",
    "OctophoneMCPHTTPServer",
    "OctophoneMCPServer",
    "PROTOCOL_VERSION",
    "SERVER_INFO",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "StdioHTTPProxy",
    "TOOLS",
    "default_state_dir",
    "ensure_http_daemon",
    "normalize_card_actions",
    "parse_bot_specs",
    "probe_http_daemon",
    "resolve_provider",
]
