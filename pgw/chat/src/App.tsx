import { useCallback, useEffect, useRef, useState, type DragEvent, type ReactNode } from "react";
import { ApiError, api, base, chat, setSession, setToken } from "./api/client";
import type { ChatEvent, ConversationSummary, ErrorView, Info, Message, SessionInfo, Status } from "./api/types";
import { Composer, type Pending } from "./components/Composer";
import { IconLock, IconSidebar, IconSliders, Mark } from "./components/Icons";
import { ModelPicker } from "./components/ModelPicker";
import { OptionsPanel, loadSampling, saveSampling, type Sampling } from "./components/OptionsPanel";
import { PlatformRail } from "./components/PlatformRail";
import { PrivacyPanel } from "./components/PrivacyPanel";
import { SettingsPanel } from "./components/SettingsPanel";
import { SetupCard, isSettingUp } from "./components/SetupCard";
import { Sidebar } from "./components/Sidebar";
import { InsecureBanner, PreviewBanner, SignIn } from "./components/SignIn";
import { type Live, Thread } from "./components/Thread";
import { download, fileName, toJSON, toMarkdown } from "./lib/export";
import { liveRate } from "./lib/format";
import { PREVIEW_TRUTH, here, onHere, setDeployment } from "./lib/place";
import { platformBase } from "./lib/platformNav";
import { indicator } from "./lib/privacy";
import { takeEarlyToken } from "./lib/early";
import { applyTheme, loadTheme, type ThemePref } from "./lib/theme";
import { forgetToken, takeTokenFromLocation } from "./lib/token";

const MODEL_KEY = "pgw-chat-model";
const ALT_KEY = "pgw-chat-alternatives";

function loadAlternatives(): number {
  try {
    const n = Number(localStorage.getItem(ALT_KEY));
    return Number.isInteger(n) && n >= 2 && n <= 4 ? n : 1;
  } catch {
    return 1; // storage blocked: off
  }
}

/** The open conversation is named in the query (`?c=<id>`), so the page's own path never changes and its relative
 * links keep working wherever the app is mounted. */
function conversationFromLocation(loc: Pick<Location, "search">): string | null {
  const id = new URLSearchParams(loc.search).get("c");
  return id && /^c_[0-9a-f]{24}$/.test(id) ? id : null;
}

function hrefFor(id: string | null): string {
  const q = new URLSearchParams(window.location.search);
  if (id) q.set("c", id);
  else q.delete("c");
  const s = q.toString();
  return base() + (s ? `?${s}` : "");
}

function apiErrorView(e: unknown): ErrorView {
  if (e instanceof ApiError) {
    if (e.status === 401)
      return { kind: "auth", title: "This tab is not connected", message: "Open PGW Chat from the link pgw chat printed (or run it again).", retryable: false };
    if (e.code === "busy") return { kind: "busy", title: "Still answering", message: e.message, retryable: true };
    // a public preview's fair-use limits: said plainly, and the message can be sent again
    if (e.code === "preview_busy") return { kind: e.code, title: "The preview is busy", message: e.message, retryable: true };
    if (e.code === "rate_limited") return { kind: e.code, title: "One moment", message: e.message, retryable: true };
    if (e.code === "preview_full") return { kind: e.code, title: "This session is full", message: e.message, retryable: false };
    if (e.code === "too_long") return { kind: e.code, title: "Too long", message: e.message, retryable: false };
    return { kind: e.code, title: "Request not accepted", message: e.message, retryable: e.status >= 500 };
  }
  if (e instanceof DOMException && e.name === "AbortError") return { kind: "aborted", title: "Stopped", message: "", retryable: true };
  return { kind: "connection", title: "PGW Chat is not running", message: `The app ${onHere()} did not answer.`, retryable: true };
}

export function NoToken() {
  return (
    <div className="gate">
      <Mark size={36} />
      <h1>Open PGW Chat from your terminal</h1>
      <p>
        This page only works in the tab that <code>pgw chat</code> opened, which holds a private key for this session.
        Run <code>pgw chat</code> again, or open the link it printed.
      </p>
    </div>
  );
}

let fileKey = 0;

export function App() {
  const [token] = useState(() => takeEarlyToken() ?? takeTokenFromLocation(window.location, window.history));
  const [session, setSess] = useState<SessionInfo | null>(null);
  const [info, setInfo] = useState<Info | null>(null);
  const [fatal, setFatal] = useState<ErrorView | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [model, setModel] = useState<string>("");
  const [convs, setConvs] = useState<ConversationSummary[]>([]);
  const [query, setQuery] = useState("");
  const [current, setCurrent] = useState<string | null>(() => conversationFromLocation(window.location));
  const [title, setTitle] = useState("");
  const [instructions, setInstructions] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [live, setLive] = useState<Live | null>(null);
  const [failure, setFailure] = useState<ErrorView | null>(null);
  const [draft, setDraft] = useState("");
  const [files, setFiles] = useState<Pending[]>([]);
  const [editing, setEditing] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [sidebar, setSidebar] = useState(() => window.matchMedia?.("(min-width: 900px)").matches ?? true);
  const [privacy, setPrivacy] = useState(false);
  const [settings, setSettings] = useState(false);
  const [options, setOptions] = useState(false);
  const [altPref, setAltPref] = useState<number>(loadAlternatives);
  const [sampling, setSampling] = useState<Sampling>(loadSampling);
  const [theme, setTheme] = useState<ThemePref>(loadTheme);
  const [now, setNow] = useState(Date.now());
  const gen = useRef<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const queryRef = useRef("");

  setToken(token);
  setSession(session);
  setDeployment(session?.deployment, session?.preview === true);

  useEffect(() => applyTheme(theme), [theme]);

  const refreshList = useCallback(() => {
    const q = queryRef.current.trim();
    api.conversations(q || undefined).then(
      (r) => {
        if (queryRef.current.trim() === q) setConvs(r.conversations);
      },
      () => undefined,
    );
  }, []);

  // who am I to this server? (`pgw chat`: the tab's token; an endpoint: a session cookie, or the sign-in page)
  useEffect(() => {
    api.session().then(setSess, (e) => setFatal(apiErrorView(e)));
  }, []);

  const signedIn = session?.signed_in ?? false;

  // An endpoint opened from the PGW platform: the platform's page handed this browser's copy of the access token
  // over in the address's fragment (already removed from the address). Sign in with it once and keep it nowhere:
  // the server answers with its session cookie, as for a token typed into the sign-in form.
  const [handoff, setHandoff] = useState<"idle" | "failed">("idle");
  const handed = useRef(false);
  useEffect(() => {
    if (!session || session.auth !== "cookie" || !token) return;
    forgetToken();
    if (session.signed_in || handed.current) return;
    handed.current = true;
    api.login(token).then(setSess, () => setHandoff("failed"));
  }, [session, token]);

  // the platform's look (a plain white canvas and its accent) when the endpoint is shown as the platform's Chat
  const platform = platformBase(session?.platform);
  useEffect(() => {
    document.documentElement.classList.toggle("platform", platform !== null);
  }, [platform]);
  // a public preview: one quiet line above everything, on every screen, that cannot be dismissed
  const preview = session?.preview === true;
  const shell = (node: ReactNode) =>
    preview ? (
      <div className="preview-shell">
        <PreviewBanner />
        {node}
      </div>
    ) : (
      node
    );
  const frame = (node: ReactNode) =>
    shell(
      platform ? (
        <div className="with-platform">
          <PlatformRail base={platform} />
          <div className="platform-main">{node}</div>
        </div>
      ) : (
        node
      ),
    );

  // boot
  useEffect(() => {
    if (!signedIn) return;
    api.info().then(
      (i) => {
        setInfo(i);
        let m = i.default_model;
        try {
          const saved = localStorage.getItem(MODEL_KEY);
          if (saved && i.models.some((x) => x.id === saved)) m = saved;
        } catch {
          // storage blocked
        }
        setModel(m);
        void api.warmup(m).catch(() => undefined);
      },
      (e) => setFatal(apiErrorView(e)),
    );
    refreshList();
  }, [signedIn, refreshList]);

  // search as you type (the server looks through titles and messages)
  useEffect(() => {
    queryRef.current = query;
    if (!signedIn) return;
    const t = setTimeout(refreshList, query ? 200 : 0);
    return () => clearTimeout(t);
  }, [query, signedIn, refreshList]);

  const idle = live === null;
  // status polling: fast while setting up, slow when ready (and once more after each answer)
  useEffect(() => {
    if (!signedIn || !model) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = () => {
      api.status(model).then(
        (s) => {
          if (stop) return;
          setStatus(s);
          timer = setTimeout(tick, s.phase === "ready" ? 5000 : 1500);
        },
        (e) => {
          if (stop) return;
          if (e instanceof ApiError && e.status === 401 && session?.auth === "cookie") setSess({ ...session, signed_in: false });
          else timer = setTimeout(tick, 4000);
        },
      );
    };
    tick();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [signedIn, model, idle, session]);

  // open a conversation
  useEffect(() => {
    if (!signedIn) return;
    if (!current) {
      setMessages([]);
      setTitle("");
      setInstructions("");
      return;
    }
    if (gen.current) return; // the stream fills it in
    api.conversation(current).then(
      (c) => {
        setMessages(c.messages);
        setTitle(c.title);
        setInstructions(c.instructions ?? "");
      },
      () => {
        setCurrent(null);
        window.history.replaceState(null, "", hrefFor(null));
      },
    );
  }, [signedIn, current]);

  useEffect(() => {
    const pop = () => setCurrent(conversationFromLocation(window.location));
    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);

  // a clock for "waiting for the GPU" and the live rate
  useEffect(() => {
    if (idle) return;
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, [idle]);

  // keep the newest text in view unless the reader scrolled up
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [messages, live?.text]);

  const stopGen = useCallback(() => {
    const g = gen.current;
    if (g && g !== "pending") void api.stop(g).catch(() => abort.current?.abort());
    else abort.current?.abort();
  }, []);

  // Esc stops the answer being written (dialogs and menus handle their own Esc first)
  useEffect(() => {
    if (idle) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented && !document.querySelector("dialog[open]")) stopGen();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [idle, stopGen]);

  const dropDraftFiles = (list: Pending[]) => {
    // files that were read but never sent are removed from the server again
    for (const f of list) if (f.doc) void api.deleteDocument(f.doc.id).catch(() => undefined);
  };

  const go = (id: string | null) => {
    if (gen.current) return;
    setFailure(null);
    if (!editing) dropDraftFiles(files);
    setFiles([]);
    setEditing(false);
    setCurrent(id);
    window.history.pushState(null, "", hrefFor(id));
    if (!window.matchMedia?.("(min-width: 900px)").matches) setSidebar(false);
  };

  const run = async (req: { message?: string; regenerate?: boolean; edit?: boolean; attachments?: string[]; alternatives?: number }) => {
    if (!info || gen.current) return;
    setFailure(null);
    const ctl = new AbortController();
    abort.current = ctl;
    gen.current = "pending";
    stick.current = true;
    const t0 = Date.now();
    const nAlt = req.alternatives && req.alternatives > 1 ? req.alternatives : 0;
    setLive({
      text: "", tokens: 0, startedAt: t0, firstAt: null, lastAt: null, rate: null,
      ...(nAlt ? { variants: Array.from({ length: nAlt }, () => ""), view: 0 } : {}),
    });
    if (req.message) {
      setMessages((ms) => {
        const out = [...ms];
        if (req.edit) {
          while (out.length && out[out.length - 1].role !== "user") out.pop();
          out.pop();
        }
        return [...out, { id: "pending-user", role: "user", content: req.message!, created_at: t0 / 1000 }];
      });
    } else {
      setMessages((ms) => {
        const out = [...ms];
        while (out.length && out[out.length - 1].role !== "user") out.pop();
        return out;
      });
    }
    let convId = current;
    const onEvent = (e: ChatEvent) => {
      if (e.type === "start") {
        gen.current = e.generation_id;
        if (!convId) {
          convId = e.conversation_id;
          setCurrent(convId);
          window.history.pushState(null, "", hrefFor(convId));
        }
        setTitle(e.title);
        if (e.user_message) {
          const um = e.user_message;
          setMessages((ms) => ms.map((m) => (m.id === "pending-user" ? um : m)));
        }
        refreshList();
      } else if (e.type === "delta") {
        const t = Date.now();
        setLive((l) => {
          if (!l) return l;
          const tokens = l.tokens + 1;
          const firstAt = l.firstAt ?? t;
          const timing = { tokens, firstAt, lastAt: t, rate: liveRate(tokens, firstAt, t) };
          if (l.variants && e.index !== undefined && e.index >= 0 && e.index < l.variants.length) {
            const variants = [...l.variants];
            variants[e.index] += e.text;
            return { ...l, ...timing, variants };
          }
          return { ...l, ...timing, text: l.text + e.text };
        });
      } else if (e.type === "waiting") {
        const wait = e.for === "masks" && e.need ? { have: e.have ?? 0, need: e.need } : null;
        setLive((l) => (l ? { ...l, wait } : l));
      } else if (e.type === "progress") {
        const reading = e.total > 0 ? { done: e.done, total: e.total } : null;
        setLive((l) => (l ? { ...l, reading } : l));
      } else if (e.type === "done" || e.type === "error") {
        setMessages((ms) => [...ms, e.message]);
        setLive(null);
      }
    };
    const params = {
      ...(sampling.temperature !== null ? { temperature: sampling.temperature } : {}),
      ...(sampling.maxTokens !== null ? { max_tokens: sampling.maxTokens } : {}),
      // a new conversation takes its instructions with its first message
      ...(!convId && instructions.trim() ? { instructions: instructions.trim() } : {}),
    };
    try {
      await chat({ conversation_id: convId, model, ...params, ...req }, onEvent, ctl.signal);
    } catch (e) {
      const v = apiErrorView(e);
      setLive((l) => {
        const text = l?.variants ? l.variants[l.view ?? 0] : l?.text;
        if (text) setMessages((ms) => [...ms, { id: "partial", role: "assistant", content: text, created_at: Date.now() / 1000, status: "stopped", verified: true }]);
        return null;
      });
      if (v.kind !== "aborted") setFailure(v);
    } finally {
      gen.current = null;
      abort.current = null;
      setLive(null);
      refreshList();
      api.status(model).then(setStatus, () => undefined);
    }
  };

  const send = () => {
    const text = draft.trim();
    if (!text) return;
    const ids = files.filter((f) => f.state === "ready" && f.doc).map((f) => f.doc!.id);
    setDraft("");
    setFiles([]);
    const edit = editing;
    setEditing(false);
    void run({ message: text, ...(ids.length ? { attachments: ids } : {}), ...(edit ? { edit: true } : {}) });
  };

  const addFiles = (list: File[]) => {
    if (!info) return;
    const max = info.limits.max_attachments ?? 8;
    const maxBytes = info.limits.max_upload_bytes ?? 20 * 1024 * 1024;
    const room = Math.max(0, max - files.length);
    const added: Pending[] = [];
    for (const file of list.slice(0, room)) {
      const key = `f${++fileKey}`;
      if (file.size > maxBytes) {
        added.push({ key, name: file.name, state: "error", error: `Too large: a file may have at most ${Math.round(maxBytes / (1024 * 1024))} MB.` });
        continue;
      }
      added.push({ key, name: file.name, state: "reading" });
      api.upload(file, model).then(
        (r) => setFiles((fs) => fs.map((f) => (f.key === key ? { ...f, state: "ready", doc: r.document, fits: r.fits, budget: r.budget, note: r.note ?? undefined } : f))),
        (e: unknown) =>
          setFiles((fs) =>
            fs.map((f) =>
              f.key === key
                ? { ...f, state: "error", error: e instanceof ApiError ? e.message.charAt(0).toUpperCase() + e.message.slice(1) + "." : `The app ${onHere()} did not answer.` }
                : f,
            ),
          ),
      );
    }
    if (list.length > room) added.push({ key: `f${++fileKey}`, name: `${list.length - room} more file${list.length - room === 1 ? "" : "s"}`, state: "error", error: `A message can carry at most ${max} files.` });
    setFiles((fs) => [...fs, ...added]);
  };

  const removeFile = (key: string) => {
    setFiles((fs) => {
      const f = fs.find((x) => x.key === key);
      if (f?.doc && !editing) void api.deleteDocument(f.doc.id).catch(() => undefined);
      return fs.filter((x) => x.key !== key);
    });
  };

  const startEdit = (m: Message) => {
    if (gen.current) return;
    setDraft(m.content);
    setFiles((m.attachments ?? []).map((a) => ({ key: `f${++fileKey}`, name: a.name, state: "ready" as const, doc: a, fits: a.mode === "whole" })));
    setEditing(true);
  };

  const cancelEdit = () => {
    setEditing(false);
    setDraft("");
    setFiles([]);
  };

  const selectModel = (m: string) => {
    setModel(m);
    setStatus(null);
    try {
      localStorage.setItem(MODEL_KEY, m);
    } catch {
      // storage blocked
    }
    void api.warmup(m).catch(() => undefined);
  };

  const pickAlternatives = (n: number) => {
    setAltPref(n);
    try {
      if (n > 1) localStorage.setItem(ALT_KEY, String(n));
      else localStorage.removeItem(ALT_KEY);
    } catch {
      // storage blocked: the choice lasts for this tab
    }
  };

  // flip the variant an answer shows (and that the conversation continues from)
  const selectVariant = (m: Message, index: number) => {
    const alts = m.alternatives;
    if (!current || !alts || index < 0 || index >= alts.length || gen.current) return;
    const cid = current;
    setMessages((ms) => ms.map((x) => (x.id === m.id ? { ...x, selected: index, content: alts[index].content } : x)));
    void api.select(cid, m.id, index).catch(() => {
      api.conversation(cid).then((c) => setMessages(c.messages), () => undefined);
    });
  };

  const remove = (id: string) => {
    void api.deleteConversation(id).then(() => {
      if (id === current) go(null);
      refreshList();
    });
  };

  const rename = (id: string, name: string) => {
    void api.updateConversation(id, { title: name }).then((r) => {
      if (id === current) setTitle(r.title);
      refreshList();
    });
  };

  const saveInstructions = (text: string) => {
    setInstructions(text);
    if (current) void api.updateConversation(current, { instructions: text }).catch(() => undefined);
  };

  const exportAs = (format: "md" | "json") => {
    if (!current) return;
    const c = { id: current, title, model, created_at: messages[0]?.created_at ?? Date.now() / 1000, updated_at: messages[messages.length - 1]?.created_at ?? Date.now() / 1000, messages, instructions };
    if (format === "md") download(fileName(title, "md"), toMarkdown(c), "text/markdown;charset=utf-8");
    else download(fileName(title, "json"), toJSON(c), "application/json");
  };

  // "Clear all data": every conversation and document on the server, and what this browser remembers
  const removeAll = () => {
    void api.deleteAll().then(() => {
      try {
        for (const k of [MODEL_KEY, ALT_KEY, "pgw-chat-sampling"]) localStorage.removeItem(k);
      } catch {
        // storage blocked
      }
      setSampling({ temperature: null, maxTokens: null });
      setAltPref(1);
      setQuery("");
      setFiles([]);
      go(null);
      refreshList();
    });
  };

  const signOut = () => {
    void api.logout().finally(() => {
      setInfo(null);
      setMessages([]);
      setConvs([]);
      setSess((s) => (s ? { ...s, signed_in: false, csrf: undefined } : s));
    });
  };

  const onDrag = (e: DragEvent) => {
    if (!info?.features?.documents || !Array.from(e.dataTransfer?.types ?? []).includes("Files")) return;
    e.preventDefault();
    setDragging(e.type !== "dragleave");
  };
  const onDrop = (e: DragEvent) => {
    if (!info?.features?.documents || !e.dataTransfer?.files?.length) return;
    e.preventDefault();
    setDragging(false);
    addFiles(Array.from(e.dataTransfer.files));
  };

  if (fatal)
    return (
      <div className="gate">
        <Mark size={36} />
        <h1>{fatal.title}</h1>
        <p>{fatal.message}</p>
      </div>
    );
  if (!session) return <div className="gate is-loading" aria-busy="true" />;
  if (!session.signed_in) {
    if (session.auth !== "cookie") return <NoToken />;
    // the hand-off is on its way: no sign-in form in between
    if (token && handoff !== "failed") return frame(<div className="gate is-loading" aria-busy="true" />);
    return frame(<SignIn onSignedIn={setSess} handedOver={handoff === "failed"} preview={preview} />);
  }
  if (!info) return frame(<div className="gate is-loading" aria-busy="true" />);

  const ind = indicator(info, status);
  const setting = isSettingUp(status);
  const blocked = status?.phase === "blocked";
  const empty = messages.length === 0 && !live;
  const mInfo = info.models.find((x) => x.id === model);
  const altOn = (info.features?.alternatives ?? false) && altPref > 1 ? altPref : 0;
  const docsOn = info.features?.documents ?? false;
  const hint = setting
    ? "Setup is still running; you can send when it is ready."
    : blocked
      ? "Paused after a failed integrity check."
      : null;
  const accept = info.documents ? info.documents.extensions.map((x) => `.${x}`).join(",") : undefined;

  const composer = (
    <Composer value={draft} onChange={setDraft} onSend={send} onStop={stopGen} streaming={live !== null}
      disabled={setting || blocked} hint={hint} maxChars={info.limits.max_message_chars} autoFocus
      files={docsOn ? files : undefined} onFiles={docsOn ? addFiles : undefined} onRemoveFile={removeFile} accept={accept}
      editing={editing} onCancelEdit={cancelEdit} />
  );

  return frame(
    <div className={`app${sidebar ? " has-sidebar" : ""}`}>
      {info.demo ? <div className="demo-banner">Demo mode: canned answers, no model and no GPU.</div> : null}
      <Sidebar open={sidebar} conversations={convs} current={current} persistent={info.history.persistent} preview={preview}
        theme={theme} query={query} onQuery={setQuery} onTheme={setTheme} onNew={() => go(null)} onOpen={go}
        onRename={rename} onDelete={remove} onDeleteAll={removeAll}
        onClose={() => setSidebar(false)} onPrivacy={() => setPrivacy(true)} onSettings={() => setSettings(true)}
        onSignOut={session.auth === "cookie" ? signOut : undefined} />
      {sidebar ? <div className="scrim" onClick={() => setSidebar(false)} aria-hidden="true" /> : null}
      <main className={`main${dragging ? " is-dragging" : ""}`} onDragEnter={onDrag} onDragOver={onDrag} onDragLeave={onDrag} onDrop={onDrop}>
        <InsecureBanner />
        <header className="topbar">
          {!sidebar ? (
            <button type="button" className="icon-btn" onClick={() => setSidebar(true)} aria-label="Open sidebar">
              <IconSidebar />
            </button>
          ) : null}
          <ModelPicker info={info} model={model} onSelect={selectModel} disabled={live !== null} />
          <span className="spacer" />
          <button type="button" className={`icon-btn${instructions.trim() || sampling.temperature !== null || sampling.maxTokens !== null ? " is-set" : ""}`}
            onClick={() => setOptions(true)} aria-label="Chat options: instructions, export, advanced" title="Chat options">
            <IconSliders />
          </button>
          <button type="button" className={`indicator is-${ind.tone}`} onClick={() => setPrivacy(true)}
            title={ind.detail} aria-label={`${ind.label}: ${ind.detail}. Show privacy details`}>
            <IconLock />
            <span className="indicator-label">{ind.label}</span>
            <span className="indicator-detail">{ind.detail}</span>
          </button>
        </header>
        <div className="scroll" ref={scroller}
          onScroll={(e) => {
            const el = e.currentTarget;
            stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}>
          {empty ? (
            <div className="welcome">
              <h1 className="welcome-title">What&rsquo;s on your mind?</h1>
              <p className="welcome-sub">
                {preview
                  ? "Our GPUs compute on encrypted data and never see your text. In this preview the client runs on our server, which does: use test data only."
                  : `Your words stay ${onHere()}. Our GPUs compute on encrypted data and never hold the keys.`}
              </p>
              <SetupCard info={info} status={status} onRetry={() => void api.warmup(model)} />
              <div className="welcome-composer">{composer}</div>
              {docsOn ? <p className="welcome-hint">Attach a PDF, a Word document or a text file to ask about it. Files are read {onHere()}.</p> : null}
            </div>
          ) : (
            <>
              <div className="column">
                <SetupCard info={info} status={status?.phase === "preparing" ? null : status} onRetry={() => void api.warmup(model)} />
                <Thread messages={messages} live={live} now={now} tripsPerToken={mInfo?.trips_per_token}
                  onRetry={() => void run({ regenerate: true })} failure={failure}
                  alternatives={altOn} onAlternatives={altOn ? () => void run({ regenerate: true, alternatives: altOn }) : undefined}
                  onSelect={selectVariant} onLiveView={(i) => setLive((l) => (l ? { ...l, view: i } : l))}
                  onEdit={editing ? undefined : startEdit} />
              </div>
            </>
          )}
        </div>
        {!empty ? (
          <div className="dock">
            {composer}
            <p className="dock-note">Answers can be wrong. {preview ? PREVIEW_TRUTH : `Plaintext never leaves ${here()}.`}</p>
          </div>
        ) : null}
        {dragging ? (
          <div className="drop-veil" aria-hidden="true">
            <span>Drop files to attach them</span>
          </div>
        ) : null}
      </main>
      {privacy ? <PrivacyPanel info={info} status={status} onClose={() => setPrivacy(false)} /> : null}
      {settings ? (
        <SettingsPanel info={info} alternatives={altPref} onAlternatives={pickAlternatives} onClose={() => setSettings(false)} />
      ) : null}
      {options ? (
        <OptionsPanel info={info} instructions={instructions} onInstructions={saveInstructions} sampling={sampling}
          onSampling={(s) => {
            setSampling(s);
            saveSampling(s);
          }}
          onExport={current && messages.length ? exportAs : undefined} onClose={() => setOptions(false)} />
      ) : null}
    </div>
  );
}
