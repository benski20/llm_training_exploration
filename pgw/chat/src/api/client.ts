// Calls to the PGW Chat server: `pgw chat` on this machine, or the customer's own endpoint (`pgw sdk serve`, where the
// app lives under /chat). Every call goes to the page's own origin and path (the CSP's connect-src 'self' enforces the
// origin); nothing is sent anywhere else.
//
// Two ways of being let in, decided by the server (GET api/session):
//   bearer: `pgw chat` handed this tab a per-launch token in the URL fragment; every call carries it.
//   cookie: an endpoint. The user signs in once with the endpoint's access token; the server answers with an
//           HttpOnly session cookie this script cannot read, and a CSRF token that state-changing calls send back.

import { readSSE } from "./sse";
import type { ChatEvent, Conversation, ConversationSummary, DocumentInfo, Info, LineReport, Message, SessionInfo, Status } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

let token: string | null = null;
let csrf: string | null = null;
let mode: "bearer" | "cookie" = "bearer";

export function setToken(t: string | null): void {
  token = t;
}

export function setSession(s: SessionInfo | null): void {
  mode = s?.auth === "cookie" ? "cookie" : "bearer";
  csrf = s?.csrf ?? null;
}

/** The app's own directory ("/" under `pgw chat`, "/chat/" on an endpoint): the page is always served from it. */
export function base(): string {
  const p = window.location.pathname;
  return p.endsWith("/") ? p : p.slice(0, p.lastIndexOf("/") + 1);
}

function url(path: string): string {
  return base() + path;
}

function headers(json: boolean, unsafe = false): Record<string, string> {
  const h: Record<string, string> = {};
  if (mode === "bearer") h.Authorization = `Bearer ${token ?? ""}`;
  else if (unsafe && csrf) h["X-PGW-CSRF"] = csrf;
  if (json) h["Content-Type"] = "application/json";
  return h;
}

function creds(): RequestCredentials {
  return mode === "cookie" ? "same-origin" : "omit";
}

async function fail(r: Response): Promise<never> {
  let code = "http_" + r.status;
  let message = r.statusText || "request failed";
  try {
    const b = (await r.json()) as { error?: { code?: string; message?: string } };
    if (b.error?.code) code = b.error.code;
    if (b.error?.message) message = b.error.message;
  } catch {
    // not JSON
  }
  throw new ApiError(r.status, code, message);
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(url(path), { headers: headers(false), cache: "no-store", credentials: creds() });
  if (!r.ok) return fail(r);
  return (await r.json()) as T;
}

async function send<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(url(path), {
    method,
    headers: headers(true, true),
    body: JSON.stringify(body ?? {}),
    cache: "no-store",
    credentials: creds(),
  });
  if (!r.ok) return fail(r);
  return (await r.json()) as T;
}

export interface Uploaded {
  document: DocumentInfo;
  /** Tokens of documents one message may bring with the model in use. */
  budget: number;
  fits: boolean;
  /** Plain words when the stock of encryption masks, not the model, is what cuts the document. */
  note?: string | null;
}

export const api = {
  /** Who am I to this server? Needs no token. */
  session: async (): Promise<SessionInfo> => {
    const r = await fetch(url("api/session"), {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      cache: "no-store",
      credentials: "same-origin",
    });
    if (!r.ok) return fail(r);
    return (await r.json()) as SessionInfo;
  },
  /** Sign in on an endpoint. The token goes to the endpoint only and is not kept by the page. */
  login: async (accessToken: string): Promise<SessionInfo> => {
    const r = await fetch(url("api/login"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token: accessToken, secure: window.location.protocol === "https:" }),
      cache: "no-store",
      credentials: "same-origin",
    });
    if (!r.ok) return fail(r);
    return (await r.json()) as SessionInfo;
  },
  logout: () => send<{ signed_in: boolean }>("POST", "api/logout"),
  info: () => get<Info>("api/info"),
  status: (model: string) => get<Status>(`api/status?model=${encodeURIComponent(model)}`),
  warmup: (model: string) => send<{ ok: boolean }>("POST", "api/warmup", { model }),
  conversations: (q?: string) =>
    get<{ conversations: ConversationSummary[]; active: string[] }>(`api/conversations${q ? `?q=${encodeURIComponent(q)}` : ""}`),
  conversation: (id: string) => get<Conversation>(`api/conversations/${encodeURIComponent(id)}`),
  updateConversation: (id: string, change: { title?: string; instructions?: string }) =>
    send<{ id: string; title: string; instructions: string }>("POST", `api/conversations/${encodeURIComponent(id)}`, change),
  deleteConversation: (id: string) => send<{ deleted: boolean }>("DELETE", `api/conversations/${encodeURIComponent(id)}`),
  /** Every conversation and every document. */
  deleteAll: () => send<{ deleted: number }>("DELETE", "api/conversations"),
  stop: (generation: string) => send<{ stopped: boolean }>("POST", `api/chat/${encodeURIComponent(generation)}/stop`),
  /** Probe traffic to the provider for a few seconds: call only when the user asks. */
  lineCheck: () => send<LineReport>("POST", "api/linecheck"),
  select: (conversation: string, messageId: string, index: number) =>
    send<{ message: Message }>("POST", `api/conversations/${encodeURIComponent(conversation)}/select`, {
      message_id: messageId,
      index,
    }),
  /** Hand a file to this app's own server, which reads its text there. It goes nowhere else. */
  upload: async (file: File, model: string, signal?: AbortSignal): Promise<Uploaded> => {
    const r = await fetch(url(`api/documents?model=${encodeURIComponent(model)}`), {
      method: "POST",
      headers: { ...headers(false, true), "Content-Type": "application/octet-stream", "X-PGW-Filename": encodeURIComponent(file.name) },
      body: file,
      cache: "no-store",
      credentials: creds(),
      signal,
    });
    if (!r.ok) return fail(r);
    return (await r.json()) as Uploaded;
  },
  deleteDocument: (id: string) => send<{ deleted: boolean }>("DELETE", `api/documents/${encodeURIComponent(id)}`),
};

export interface ChatRequest {
  conversation_id: string | null;
  model: string;
  message?: string;
  regenerate?: boolean;
  /** Replace the last user message with `message` and answer it again. */
  edit?: boolean;
  /** Ids of uploaded documents this message carries. */
  attachments?: string[];
  /** The conversation's instructions (system prompt), when starting a conversation with some. */
  instructions?: string;
  temperature?: number;
  max_tokens?: number;
  /** 2-4: that many alternative answers, decoded together. */
  alternatives?: number;
}

/** POST api/chat and hand every event to `onEvent` until the stream ends (or `signal` aborts it). */
export async function chat(req: ChatRequest, onEvent: (e: ChatEvent) => void, signal?: AbortSignal): Promise<void> {
  const r = await fetch(url("api/chat"), {
    method: "POST",
    headers: headers(true, true),
    body: JSON.stringify(req),
    cache: "no-store",
    credentials: creds(),
    signal,
  });
  if (!r.ok) return fail(r);
  if (!r.body) throw new ApiError(0, "no_body", "the response had no body");
  await readSSE(r.body, (data) => {
    try {
      onEvent(JSON.parse(data) as ChatEvent);
    } catch {
      // a malformed event is ignored
    }
  });
}
