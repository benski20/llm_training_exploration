// Shapes of the PGW Chat API (src/pgw/chat/server.py).

export interface ModelInfo {
  id: string;
  label: string;
  params?: string;
  note?: string;
  trips_per_token?: number;
  download_gb?: number;
  disk_gb?: number;
  stream_disk_gb?: number;
  memory_gb?: number;
  cpus?: number;
}

export interface Settings {
  mask_scheme: string | null;
  masked_head: string;
  prefix_cache: string; // "auto" | "on" | "off"
  speculation: string;
  factory_weights: string; // "pack" | "stream"
  usage_reports: boolean;
  service_url?: string | null;
}

/** GET api/session: how this server lets a browser in, and whether this one is in. */
export interface SessionInfo {
  app: string;
  /** bearer: the per-launch token of `pgw chat`; cookie: sign-in with the endpoint's access token. */
  auth: "bearer" | "cookie";
  deployment: Deployment;
  signed_in: boolean;
  /** Cookie sessions: sent back in X-PGW-CSRF on state-changing calls. */
  csrf?: string;
  /** An endpoint that knows the PGW platform's address: the page shows the platform's navigation as links to it. */
  platform?: string;
  /** A public preview (`pgw sdk serve --chat-preview`): the client runs on the operator's server, which sees the
   * visitors' text; the page shows a banner and words its privacy statements accordingly. */
  preview?: boolean;
}

/** local: `pgw chat` on the user's own computer; endpoint: a server in the customer's own account. */
export type Deployment = "local" | "endpoint";

/** An uploaded document, as lists and upload replies carry it (never its text). */
export interface DocumentInfo {
  id: string;
  name: string;
  kind: "text" | "pdf" | "docx";
  bytes: number;
  pages: number | null;
  pages_read: number | null;
  truncated: boolean;
  /** What was cut when the file was read ("the first 400 of 912 pages were read"). */
  note: string | null;
  tokens: number;
  /** false: `tokens` is an estimate (the model's tokenizer was not loaded yet). */
  tokens_exact: boolean;
  chars: number;
  passages: number;
}

/** A document as a sent message carries it: what the model was given of it. */
export interface Attachment extends DocumentInfo {
  mode: "whole" | "passages" | "beginning" | "none";
  used_passages: number;
  used_tokens: number;
  notice: string | null;
}

export interface Info {
  app: string;
  version: string;
  deployment: Deployment;
  auth?: "bearer" | "cookie";
  demo: boolean;
  /** A public preview: see SessionInfo.preview. */
  preview?: boolean;
  default_model: string;
  recommended_model: string;
  models: ModelInfo[];
  /** A public preview tells nothing about its machine: every figure is null. */
  device: { cpus: number | null; memory_gb: number | null; free_disk_gb: number | null };
  settings: Settings;
  /** scope "session" (a public preview): kept in memory for this browser session only. */
  history: { persistent: boolean; location: string | null; scope?: "session" };
  limits: {
    max_message_chars: number;
    max_tokens: number;
    max_tokens_limit?: number;
    max_alternatives?: number;
    max_instructions_chars?: number;
    max_upload_bytes?: number;
    max_attachments?: number;
    /** Tokens of attached documents one message may bring. */
    document_tokens?: number;
    context_tokens?: number | null;
    /** A public preview: the longest prompt, and chat requests per minute from one client address. */
    prompt_tokens?: number;
    requests_per_min?: number;
    max_conversations?: number;
  };
  /** File name extensions the server reads. */
  documents?: { extensions: string[]; pdf: boolean };
  /** What this server offers (absent: an older server, none). */
  features?: { line_check: boolean; alternatives: boolean; documents?: boolean };
}

/** The line check (`pgw sdk netcheck`, POST /api/linecheck): measured on this machine, kept on this machine. */
export interface LineReport {
  host: string;
  port: number;
  interface: "wifi" | "wired" | "unknown" | string;
  idle_rtt_ms: number | null;
  loaded_down_rtt_ms: number | null;
  loaded_up_rtt_ms: number | null;
  down_mbit: number | null;
  up_mbit: number | null;
  grade: string; // A-F, "?" when unmeasured
  probe_endpoint: boolean;
  advice: string[];
  model_tok_s: number | null;
}

export interface Alternative {
  content: string;
  finish_reason?: string | null;
}

export type Phase =
  | "idle"
  | "starting"
  | "enrolling"
  | "provisioning"
  | "connecting"
  | "setup"
  | "preparing"
  | "ready"
  | "stalled"
  | "blocked"
  | "failed";

export interface ErrorView {
  kind: string;
  title: string;
  message: string;
  code?: string;
  retryable: boolean;
}

export interface Status {
  model: string;
  phase: Phase;
  title: string;
  detail: string | null;
  percent: number | null;
  eta_s: number | null;
  masks_available: number | null;
  requests: number;
  verified_requests: number;
  integrity_failures: number;
  last_verified_at: number | null;
  lane: string | null;
  masked_head: boolean;
  prefix_cache: boolean;
  mask_scheme: string | null;
  error: ErrorView | null;
  /** The stock of one-time encryption masks (absent: an older server, or no figures yet). */
  mask_stock?: MaskStock | null;
}

/** One-time encryption masks: how many are ready, how many the server keeps at most, what a request waits for. */
export interface MaskStock {
  ready: number | null;
  capacity: number | null;
  /** The longest prompt (tokens) one message can bring when the stock is full. */
  prompt_tokens_max: number | null;
  slots_per_s: number | null;
  waiting: { needed: number; available: number } | null;
  /** A long message takes its masks as they are made: the stock's size does not limit a prompt. */
  stream?: boolean;
}

export interface Usage {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  cached_tokens: number | null;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: number;
  model?: string;
  status?: "done" | "stopped" | "error";
  verified?: boolean;
  finish_reason?: string | null;
  usage?: Usage | null;
  error?: ErrorView | null;
  elapsed_s?: number;
  ttft_s?: number | null;
  tokens_per_s?: number | null;
  /** Answers generated as alternatives (n > 1): every variant, and the one the conversation continues from. */
  alternatives?: Alternative[];
  selected?: number;
  /** A user message: the documents sent with it and what was used of each. */
  attachments?: Attachment[];
}

export interface ConversationSummary {
  id: string;
  title: string;
  model: string | null;
  created_at: number;
  updated_at: number;
  messages: number;
  /** Search results: where the query matched, and the words around it in a message. */
  match?: "title" | "message";
  snippet?: string;
}

export interface Conversation {
  id: string;
  title: string;
  model: string | null;
  created_at: number;
  updated_at: number;
  messages: Message[];
  /** The system prompt of this conversation. */
  instructions?: string;
}

export type ChatEvent =
  | {
      type: "start";
      conversation_id: string;
      generation_id: string;
      model: string;
      title: string;
      user_message: Message | null;
      alternatives?: number;
    }
  | { type: "delta"; text: string; index?: number }
  /** Sent while the request waits for one-time encryption masks (`for: null`: it no longer waits). */
  | { type: "waiting"; for: "masks" | null; have?: number; need?: number }
  /** Sent while the model reads a long prompt before the answer starts: tokens read of all (counts only). */
  | { type: "progress"; phase: "prompt"; done: number; total: number }
  | { type: "done"; message: Message; error: null }
  | { type: "error"; message: Message; error: ErrorView };
