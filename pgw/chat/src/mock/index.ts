// Mock mode (`npm run dev:mock`, `npm run build:mock`): a fake `pgw chat` server inside the page, with canned
// streamed answers, for UI work, screenshots and tests. `?state=` picks what the status endpoint reports:
// ready (default), setup, preparing, provisioning, stalled, blocked, empty (no saved chats), slow (slow streaming).
// `?linecheck=fail` makes the line check fail.

import type { Attachment, ChatEvent, Conversation, DocumentInfo, Info, LineReport, Message, Status } from "../api/types";

const MODELS = [
  { id: "qwen2.5-0.5b-instruct", label: "Qwen2.5 0.5B", params: "0.5B", trips_per_token: 97, download_gb: 1, disk_gb: 10, stream_disk_gb: 9, memory_gb: 8, cpus: 4, note: "Fastest to set up; short, simple answers" },
  { id: "qwen2.5-1.5b-instruct", label: "Qwen2.5 1.5B", params: "1.5B", trips_per_token: 113, download_gb: 3, disk_gb: 13, stream_disk_gb: 11, memory_gb: 8, cpus: 4, note: "Good default for most laptops" },
  { id: "qwen2.5-3b-instruct", label: "Qwen2.5 3B", params: "3B", trips_per_token: 145, download_gb: 6, disk_gb: 17, stream_disk_gb: 14, memory_gb: 16, cpus: 8, note: "Better answers; Qwen research licence" },
  { id: "qwen2.5-7b-instruct", label: "Qwen2.5 7B", params: "7B", trips_per_token: 113, download_gb: 11, disk_gb: 26, stream_disk_gb: 20, memory_gb: 32, cpus: 16, note: "Best answers; needs a strong machine" },
];

export const ANSWER =
  "The encryption keeps your words on this computer. Before each layer runs on the GPU, the app encrypts its " +
  "input with a fresh one-time mask, so the GPU only ever sees noise-like numbers:\n\n" +
  "1. **Encrypt** the input `x` with a one-time mask `r`.\n" +
  "2. The GPU computes `W(x + r)` on the encrypted row.\n" +
  "3. This computer removes `W r` and **checks** the result before using it.\n\n" +
  "```python\ny = unmask(gpu_matmul(x + r)) # verified here\n```\n\n" +
  "The GPU service still sees *metadata*: the model, token counts and timing.";

export const VARIANTS = [
  "One way to put it: every layer runs on **encrypted** numbers on the GPU, and this computer checks every result.",
  "Another take: the GPU only sees one-time-padded rows; this computer removes the pads and verifies the product.",
  "In short: your words stay here, the provider computes on noise, and a cheap random test catches wrong answers.",
  "Put simply: masks hide the inputs, Freivalds' test checks the outputs, and nothing leaves in the clear.",
];

export const LINE_REPORT: LineReport = {
  host: "gpu.example.com", port: 443, interface: "wifi", idle_rtt_ms: 18.4, loaded_down_rtt_ms: 61.0,
  loaded_up_rtt_ms: 95.2, down_mbit: 412, up_mbit: 38.5, grade: "D", probe_endpoint: true, model_tok_s: 0.31,
  advice: [
    "Bufferbloat: your RTT rises by 77 ms under load. Enable SQM / smart queue management on your router (fq_codel or cake), or avoid big uploads while chatting.",
    "You are on Wi-Fi: a cable to the router usually cuts a few ms of RTT and most of the jitter.",
  ],
};

function now(): number {
  return Date.now() / 1000;
}

function seed(): Map<string, Conversation> {
  const t = now();
  const mk = (id: string, title: string, age: number, msgs: [string, string][]): Conversation => ({
    id,
    title,
    model: "qwen2.5-1.5b-instruct",
    created_at: t - age,
    updated_at: t - age,
    messages: msgs.flatMap(([q, a], i) => [
      { id: `${id}u${i}`, role: "user", content: q, created_at: t - age } as Message,
      {
        id: `${id}a${i}`,
        role: "assistant",
        content: a,
        created_at: t - age,
        status: "done",
        verified: true,
        tokens_per_s: 4.2,
        elapsed_s: 21.4,
        usage: { prompt_tokens: 40, completion_tokens: 88, cached_tokens: 0 },
      } as Message,
    ]),
  });
  const convs = [
    mk("c_000000000000000000000001", "How does the encryption keep my words private?", 600, [
      ["How does the encryption keep my words private?", ANSWER],
    ]),
    mk("c_000000000000000000000002", "Draft a polite note to my landlord", 7200, [
      ["Draft a polite note to my landlord about the heating.", "Here is a short draft:\n\n> Dear Ms Rossi, the heating in flat 3 has not worked since Monday..."],
    ]),
    mk("c_000000000000000000000003", "Explain Freivalds' algorithm simply", 3 * 86400, [
      ["Explain Freivalds' algorithm simply", "Pick a random vector `v` and compare `A(Bv)` with `Cv`: two cheap products instead of a full one."],
    ]),
    mk("c_000000000000000000000004", "Weekend trip ideas near the coast", 12 * 86400, [
      ["Weekend trip ideas near the coast", "- A ferry to the islands\n- A cliff walk\n- A seafood market morning"],
    ]),
  ];
  return new Map(convs.map((c) => [c.id, c]));
}

export function installMock(win: Window & typeof globalThis = window): void {
  const params = new URLSearchParams(win.location.search);
  const state = params.get("state") ?? "ready";
  const convs = state === "empty" || state === "setup" ? new Map<string, Conversation>() : seed();
  let verified = 3;
  const delay = state === "slow" ? 450 : 45;
  const stops = new Set<string>();

  const info: Info = {
    app: "PGW Chat",
    version: "0.1.0",
    deployment: "local",
    demo: false,
    default_model: "qwen2.5-1.5b-instruct",
    recommended_model: "qwen2.5-1.5b-instruct",
    models: MODELS,
    device: { cpus: 8, memory_gb: 16, free_disk_gb: 182 },
    settings: { mask_scheme: "pks-v3", masked_head: "auto", prefix_cache: "auto", speculation: "off", factory_weights: "stream", usage_reports: true, service_url: "https://gpu.example.com" },
    history: { persistent: true, location: "~/.local/state/pgw/chat/conversations" },
    limits: { max_message_chars: 32000, max_tokens: 1024, max_tokens_limit: 8192, max_alternatives: 4, max_instructions_chars: 8000, max_upload_bytes: 20 * 1024 * 1024, max_attachments: 8, document_tokens: 4000, context_tokens: 32768 },
    documents: { extensions: ["csv", "docx", "json", "md", "pdf", "py", "txt"], pdf: true },
    features: { line_check: true, alternatives: true, documents: true },
  };
  // `?state=signin`: an endpoint whose sign-in has not happened yet (any token of 8+ characters is accepted)
  // `?preview=1`: a public preview (an endpoint whose client runs on our server; `&state=signin`: before sign-in)
  const preview = params.get("preview") === "1";
  let signedIn = state !== "signin";
  const endpoint = preview || state === "signin" || params.get("deployment") === "endpoint";
  if (endpoint) info.deployment = "endpoint";
  if (preview) {
    info.preview = true;
    info.models = MODELS.filter((m) => m.id === info.default_model);
    info.device = { cpus: null, memory_gb: null, free_disk_gb: null };
    info.settings = { ...info.settings, service_url: null };
    info.history = { persistent: false, location: null, scope: "session" };
    info.limits = { ...info.limits, max_tokens: 512, max_tokens_limit: 512, max_upload_bytes: 5 * 1024 * 1024, prompt_tokens: 4000, requests_per_min: 6 };
    info.features = { line_check: false, alternatives: false, documents: true };
    if (params.get("chats") !== "seed") convs.clear();
  }
  const docs = new Map<string, DocumentInfo>();

  const status = (model: string): Status => {
    const base: Status = {
      model, phase: "ready", title: "Ready", detail: null, percent: null, eta_s: null, masks_available: 4096,
      requests: verified, verified_requests: verified, integrity_failures: 0, last_verified_at: now() - 30, lane: "open",
      masked_head: true, prefix_cache: false, mask_scheme: "pks-v3", error: null,
    };
    if (state === "setup")
      return { ...base, phase: "setup", title: "First-time setup on this machine", detail: "Building the one-time pks-v3 hint, 42% done (about 6 min left), then the first mask segment", percent: 42, eta_s: 372, masks_available: 0, verified_requests: 0, requests: 0 };
    if (state === "preparing")
      return { ...base, phase: "preparing", title: "Preparing encryption masks", detail: "The background mask factory is making the next batch.", percent: null, eta_s: null, masks_available: 0 };
    if (state === "provisioning")
      return { ...base, phase: "provisioning", title: "Downloading the public model files", detail: "artifacts 412 / 1,630 MB", percent: 25, masks_available: null, verified_requests: 0 };
    if (state === "stalled")
      return { ...base, phase: "stalled", title: "Provider unreachable", detail: "the provider (https://gpu.example.com) has not answered for 134s (ConnectError)", error: { kind: "connection", title: "Provider unreachable", message: "", retryable: true } };
    if (state === "blocked")
      return { ...base, phase: "blocked", title: "Paused after a failed integrity check", detail: "A result from the provider failed its check and was discarded.", integrity_failures: 1 };
    return base;
  };

  const json = (data: unknown, code = 200) =>
    new Response(JSON.stringify(data), { status: code, headers: { "Content-Type": "application/json" } });

  const stream = (events: (push: (e: ChatEvent) => void, done: () => boolean) => Promise<void>) => {
    const enc = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      async start(ctrl) {
        let closed = false;
        await events(
          (e) => {
            if (!closed) ctrl.enqueue(enc.encode(`data: ${JSON.stringify(e)}\n\n`));
          },
          () => closed,
        );
        closed = true;
        ctrl.close();
      },
    });
    return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  };

  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  const real = win.fetch.bind(win);

  win.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, win.location.href);
    const at = url.pathname.indexOf("/api/");
    if (at < 0) return real(input, init);
    const method = (init?.method ?? "GET").toUpperCase();
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : {};
    const p = url.pathname.slice(at);
    if (p === "/api/session")
      return json({ app: "PGW Chat", auth: endpoint ? "cookie" : "bearer", deployment: info.deployment, signed_in: endpoint ? signedIn : !!(init?.headers as Record<string, string> | undefined)?.Authorization, ...(endpoint && signedIn ? { csrf: "mock-csrf" } : {}), ...(preview ? { preview: true } : {}) });
    if (p === "/api/login" && method === "POST") {
      await sleep(200);
      if (String(body.token ?? "").length < 8) return json({ error: { code: "wrong_token", message: "that is not the access token of this endpoint" } }, 401);
      signedIn = true;
      return json({ app: "PGW Chat", auth: "cookie", deployment: info.deployment, signed_in: true, csrf: "mock-csrf", ...(preview ? { preview: true } : {}) });
    }
    if (p === "/api/logout") {
      signedIn = false;
      return json({ signed_in: false });
    }
    if (p === "/api/documents" && method === "POST") {
      await sleep(state === "slow" ? 2500 : 400);
      const file = init?.body as File;
      const name = decodeURIComponent((init?.headers as Record<string, string>)["X-PGW-Filename"] ?? "file.txt");
      const ext = name.split(".").pop()?.toLowerCase() ?? "";
      if (!info.documents?.extensions.includes(ext))
        return json({ error: { code: "unsupported_type", message: "this file type is not supported: attach text, Markdown, CSV, JSON, source code, PDF or Word (.docx)" } }, 415);
      const bytes = typeof file?.size === "number" ? file.size : 1000;
      const big = /annual|report|large/i.test(name);
      const tokens = big ? 61240 : Math.max(12, Math.round(bytes / 4));
      const d: DocumentInfo = {
        id: "d_" + Math.random().toString(16).slice(2).padEnd(24, "0").slice(0, 24), name, kind: ext === "pdf" ? "pdf" : ext === "docx" ? "docx" : "text",
        bytes, pages: ext === "pdf" ? (big ? 184 : 3) : null, pages_read: ext === "pdf" ? (big ? 184 : 3) : null, truncated: false, note: null,
        tokens, tokens_exact: true, chars: tokens * 4, passages: Math.max(1, Math.round(tokens / 220)),
      };
      docs.set(d.id, d);
      return json({ document: d, budget: 4000, fits: tokens <= 4000 }, 201);
    }
    const dm = /^\/api\/documents\/(d_\w+)$/.exec(p);
    if (dm && method === "DELETE") return json({ deleted: docs.delete(dm[1]) });
    if (p === "/api/info") return json(info);
    if (p === "/api/status") return json(status(url.searchParams.get("model") ?? info.default_model));
    if (p === "/api/warmup") return json({ ok: true }, 202);
    if (p === "/api/linecheck" && method === "POST") {
      await sleep(state === "slow" ? 3000 : 300);
      if (params.get("linecheck") === "fail")
        return json({ error: { code: "linecheck_failed", message: "the line check failed (ConnectionRefusedError)" } }, 502);
      return json(LINE_REPORT);
    }
    const sel = /^\/api\/conversations\/([\w]+)\/select$/.exec(p);
    if (sel && method === "POST") {
      const c = convs.get(sel[1]);
      const m = c?.messages.find((x) => x.id === body.message_id);
      const alt = m?.alternatives?.[body.index];
      if (!m || !alt) return json({ error: { code: "not_found", message: "no such answer variant" } }, 404);
      m.content = alt.content;
      m.selected = body.index;
      return json({ message: m });
    }
    if (p === "/api/conversations" && method === "GET") {
      const q = (url.searchParams.get("q") ?? "").toLowerCase();
      return json({
        conversations: [...convs.values()]
          .filter((c) => !q || c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q)))
          .sort((a, b) => b.updated_at - a.updated_at)
          .map((c) => {
            const hit = q && !c.title.toLowerCase().includes(q) ? c.messages.find((m) => m.content.toLowerCase().includes(q)) : undefined;
            return { id: c.id, title: c.title, model: c.model, created_at: c.created_at, updated_at: c.updated_at, messages: c.messages.length, ...(hit ? { match: "message", snippet: hit.content.slice(0, 70) } : {}) };
          }),
        active: [],
      });
    }
    if (p === "/api/conversations" && method === "DELETE") {
      const n = convs.size;
      convs.clear();
      return json({ deleted: n });
    }
    const cm = /^\/api\/conversations\/([\w]+)$/.exec(p);
    if (cm) {
      const c = convs.get(cm[1]);
      if (!c) return json({ error: { code: "not_found", message: "no such conversation" } }, 404);
      if (method === "DELETE") {
        convs.delete(cm[1]);
        return json({ deleted: true });
      }
      if (method === "POST") {
        if (typeof body.title === "string") c.title = body.title.slice(0, 80);
        if (typeof body.instructions === "string") c.instructions = body.instructions;
        return json({ id: c.id, title: c.title, instructions: c.instructions ?? "" });
      }
      return json(c);
    }
    const sm = /^\/api\/chat\/(g_\w+)\/stop$/.exec(p);
    if (sm) {
      stops.add(sm[1]);
      return json({ stopped: true });
    }
    if (p === "/api/chat") {
      let conv = body.conversation_id ? convs.get(body.conversation_id) : undefined;
      if (!conv) {
        const id = "c_" + Math.random().toString(16).slice(2).padEnd(24, "0").slice(0, 24);
        conv = { id, title: "", model: body.model, created_at: now(), updated_at: now(), messages: [] };
        convs.set(id, conv);
      }
      const c = conv;
      let userMsg: Message | null = null;
      if (typeof body.instructions === "string") c.instructions = body.instructions;
      if (!body.regenerate) {
        if (body.edit) {
          while (c.messages.length && c.messages[c.messages.length - 1].role !== "user") c.messages.pop();
          c.messages.pop();
        }
        const atts: Attachment[] = ((body.attachments ?? []) as string[]).flatMap((id) => {
          const d = docs.get(id);
          if (!d) return [];
          const whole = d.tokens <= 4000;
          const used = whole ? d.passages : 17;
          return [{ ...d, mode: whole ? "whole" : "passages", used_passages: used, used_tokens: whole ? d.tokens : 3890,
            notice: whole ? null : `${used} of ${d.passages} passages used, the ones closest to your question (pages 4-6, 41, 97-99): the whole document does not fit the model's context` } as Attachment];
        });
        userMsg = { id: "m_" + Math.random().toString(16).slice(2, 18), role: "user", content: body.message, created_at: now(), ...(atts.length ? { attachments: atts } : {}) };
        c.messages.push(userMsg);
        if (!c.title) c.title = String(body.message).slice(0, 80);
      } else {
        while (c.messages.length && c.messages[c.messages.length - 1].role !== "user") c.messages.pop();
      }
      const gid = "g_" + Math.random().toString(16).slice(2, 18).padEnd(16, "0");
      const text: string = String(body.message ?? "");
      return stream(async (push, closed) => {
        push({ type: "start", conversation_id: c.id, generation_id: gid, model: body.model, title: c.title, user_message: userMsg, ...(Number(body.alternatives) > 1 ? { alternatives: Number(body.alternatives) } : {}) });
        const t0 = performance.now();
        if (text.startsWith("/error")) {
          await sleep(500);
          const kind = text.split(" ")[1] ?? "connection";
          const err = kind === "integrity"
            ? { kind, title: "Integrity check failed: answer discarded", message: "A result from the provider failed its integrity check, so it was discarded and nothing unverified was shown.", retryable: false }
            : { kind: "connection", title: "Provider unreachable", message: "connection failed (ConnectError)", retryable: true };
          const m: Message = { id: "m_err", role: "assistant", content: "", created_at: now(), status: "error", verified: false, error: err };
          c.messages.push(m);
          push({ type: "error", message: m, error: err });
          return;
        }
        await sleep(state === "slow" ? 7000 : 500);
        const nAlt = Number(body.alternatives) > 1 ? Number(body.alternatives) : 0;
        if (nAlt) {
          const texts = Array.from({ length: nAlt }, (_, i) => VARIANTS[i % VARIANTS.length]);
          const ws = texts.map((t) => t.split(" "));
          const outs = texts.map(() => "");
          let stopped = false;
          for (let step = 0; step < Math.max(...ws.map((w) => w.length)) && !stopped; step++) {
            if (stops.has(gid) || closed()) {
              stopped = true;
              break;
            }
            ws.forEach((w, i) => {
              if (step < w.length) {
                const piece = w[step] + (step < w.length - 1 ? " " : "");
                outs[i] += piece;
                push({ type: "delta", text: piece, index: i });
              }
            });
            await sleep(delay);
          }
          verified += 1;
          const m: Message = {
            id: "m_" + Math.random().toString(16).slice(2, 18), role: "assistant", content: outs[0], created_at: now(),
            status: stopped ? "stopped" : "done", verified: true, finish_reason: stopped ? null : "stop",
            usage: { prompt_tokens: 30, completion_tokens: ws.reduce((a, w) => a + w.length, 0), cached_tokens: 0 },
            elapsed_s: (performance.now() - t0) / 1000, ttft_s: 0.5, tokens_per_s: 31.4,
            alternatives: outs.map((content) => ({ content, finish_reason: stopped ? null : "stop" })), selected: 0,
          };
          c.messages.push(m);
          c.updated_at = now();
          push({ type: "done", message: m, error: null });
          return;
        }
        const words = ANSWER.split(" ");
        let out = "";
        let stopped = false;
        for (let i = 0; i < words.length; i++) {
          if (stops.has(gid) || closed()) {
            stopped = true;
            break;
          }
          const w = words[i] + (i < words.length - 1 ? " " : "");
          out += w;
          push({ type: "delta", text: w });
          await sleep(delay);
        }
        verified += 1;
        const el = (performance.now() - t0) / 1000;
        const m: Message = {
          id: "m_" + Math.random().toString(16).slice(2, 18), role: "assistant", content: out, created_at: now(),
          status: stopped ? "stopped" : "done", verified: true, finish_reason: stopped ? null : "stop",
          usage: { prompt_tokens: 30, completion_tokens: words.length, cached_tokens: 0 }, elapsed_s: el, ttft_s: 0.5,
          tokens_per_s: state === "slow" ? 2.2 : 18.5,
        };
        c.messages.push(m);
        c.updated_at = now();
        push({ type: "done", message: m, error: null });
      });
    }
    return json({ error: { code: "not_found", message: "no such endpoint" } }, 404);
  };
}
