export declare const DEFAULT_URL: "wss://api.octophone.dev/bot/v1"

export interface OctophoneCapabilities {
  mode?: "text_bridge" | "realtime" | "webrtc" | (string & {})
  audio?: boolean
  video?: boolean
  cards?: boolean
  vision?: boolean
  [key: string]: unknown
}

export interface OctophoneOptions {
  /** Bot token. Falls back to `OCTOPHONE_TOKEN` or `BOT_TOKEN` in `process.env`. */
  token?: string
  /** WebSocket gateway URL. Defaults to `OCTOPHONE_URL` or `wss://api.octophone.dev/bot/v1`. */
  url?: string
  /** Shorthand capability mode (`"realtime"` / `"webrtc"` or `"text_bridge"`). */
  mode?: "text_bridge" | "realtime" | "webrtc" | (string & {})
  /** Explicit capabilities payload advertised in `bot.ready`. */
  capabilities?: OctophoneCapabilities
  /** Delay in milliseconds before reconnecting after a disconnect (`0` disables reconnect). */
  reconnectMs?: number
}

export interface BotInfo {
  id?: string
  name?: string
  handle?: string
  [key: string]: unknown
}

export interface CardActionOption {
  id: string
  label: string
  style?: "primary" | "secondary" | "danger" | (string & {})
}

export interface Card {
  title: string
  body?: string
  actions?: CardActionOption[]
  [key: string]: unknown
}

export interface TurnUser {
  id?: string
  name?: string
  [key: string]: unknown
}

export interface TurnFrame {
  [key: string]: unknown
}

export interface Turn {
  turnId: string
  threadId: string
  callId: string | null
  channel: "voice" | "chat" | (string & {})
  user: TurnUser | undefined
  text: string
  frames: TurnFrame[]
  signal: AbortSignal
  spokenText: string
  droppedMs: number | null
  setState(state: string, label?: string): void
  delta(text: string): void
  card(card: Card): void
  done(): void
}

export interface CardActionEvent {
  threadId: string
  callId: string | null
  messageId: string | null
  actionId: string
  say(text: string): void
}

export interface CallStartedEvent {
  type: "call.started"
  call_id: string
  mode?: string
  [key: string]: unknown
}

export interface CallEndedEvent {
  type: "call.ended"
  call_id: string
  reason?: string
  [key: string]: unknown
}

export interface CallTextEvent {
  type: "call.text"
  call_id: string
  text?: string
  [key: string]: unknown
}

export interface SendMessageOptions {
  card?: Card | null
  callId?: string | null
}

export interface RingOptions {
  kind?: "conversation" | "alert" | (string & {})
  reason?: string | null
  greeting?: string | null
}

export interface SendTranscriptOptions {
  role?: "bot" | "user" | (string & {})
  delta?: string
  messageId?: string | null
  final?: boolean
}

export interface WebRTCIceServer {
  urls: string | string[]
  username?: string
  credential?: string
}

export interface WebRTCParticipant {
  id: string
  [key: string]: unknown
}

export interface WebRTCRemoteTrackInfo {
  mid: string
  kind?: string
  source?: string
  participant_id?: string
  [key: string]: unknown
}

export interface WebRTCCallSessionOptions {
  /** Custom `RTCPeerConnection` constructor (e.g. from `werift` in Node.js). */
  RTCPeerConnection?: typeof RTCPeerConnection
  /** Optional list of published track source names. */
  publish?: string[] | null
  /** Milliseconds to wait for initial ICE candidate gathering (default `150`). */
  iceCandidateWaitMs?: number
  /** Milliseconds to wait for ICE/DTLS connection (default `15000`). */
  connectTimeoutMs?: number
}

export interface JoinWebRTCOptions extends WebRTCCallSessionOptions {
  /** Outgoing media tracks keyed by source name (e.g. `{ mic: audioTrack }`). */
  tracks?: Record<string, MediaStreamTrack>
}

export interface WebRTCTrackEvent {
  track: MediaStreamTrack
  streams: readonly MediaStream[]
  transceiver: RTCRtpTransceiver | null
  mid: string | null
}

export interface WebRTCTracksEvent {
  added: WebRTCRemoteTrackInfo[]
  removed: string[]
  reset: boolean
  all: WebRTCRemoteTrackInfo[]
}

export interface WebRTCRoomEvent {
  event: string
  participant?: WebRTCParticipant
}

export interface WebRTCEventMap {
  participants: WebRTCParticipant[]
  connection: RTCPeerConnectionState
  track: WebRTCTrackEvent
  connected: { participantId: string | null }
  tracks: WebRTCTracksEvent
  room_event: WebRTCRoomEvent
  closed: { callId: string; reason?: string }
  error: unknown
}

export type WebRTCLocalTrackEntry = {
  track: MediaStreamTrack | null
  transceiver: RTCRtpTransceiver
  muted: boolean
}

export declare class WebRTCCallSession {
  bot: Octophone
  callId: string
  RTCPeerConnection: typeof RTCPeerConnection | undefined
  publishSources: string[] | null
  iceCandidateWaitMs: number
  connectTimeoutMs: number
  pc: RTCPeerConnection | null
  participantId: string | null
  iceServers: WebRTCIceServer[]
  participants: WebRTCParticipant[]
  remoteTracks: Map<string, WebRTCRemoteTrackInfo>
  localTracks: Map<string, WebRTCLocalTrackEntry>

  constructor(bot: Octophone, callId: string, opts?: WebRTCCallSessionOptions)

  on<K extends keyof WebRTCEventMap>(
    event: K,
    fn: (payload: WebRTCEventMap[K]) => void,
  ): () => void
  on(event: string, fn: (payload: unknown) => void): () => void

  join(tracks?: Record<string, MediaStreamTrack>): Promise<this>
  mute(source: string, muted: boolean): void
  sendTranscript(text: string, opts?: SendTranscriptOptions): Promise<Record<string, unknown>>
  leave(): Promise<void>
}

export declare class Octophone {
  token: string
  url: string
  capabilities: OctophoneCapabilities
  reconnectMs: number
  bot?: BotInfo

  constructor(token?: string | OctophoneOptions, opts?: OctophoneOptions)

  onTurn(fn: (turn: Turn) => void | Promise<void>): this
  onCardAction(fn: (action: CardActionEvent) => void | Promise<void>): this
  onCallStarted(fn: (event: CallStartedEvent) => void | Promise<void>): this
  onCallEnded(fn: (event: CallEndedEvent) => void | Promise<void>): this
  onCallText(fn: (event: CallTextEvent) => void | Promise<void>): this

  joinWebRTC(callId: string, opts?: JoinWebRTCOptions): Promise<WebRTCCallSession>
  sendTranscript(
    callId: string,
    text: string,
    opts?: SendTranscriptOptions,
  ): Promise<Record<string, unknown>>
  endCall(callId: string, reason?: string): Promise<Record<string, unknown>>

  connect(): Promise<BotInfo>
  close(): void
  sendMessage(text: string, opts?: SendMessageOptions): void
  ring(opts?: RingOptions): void
  sayOnCall(callId: string, text: string): void
}
