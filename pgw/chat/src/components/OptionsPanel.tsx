import { useEffect, useRef, useState } from "react";
import type { Info } from "../api/types";
import { count } from "../lib/format";
import { IconClose, IconDownload } from "./Icons";

/** Sampling choices, kept in this browser. `null`: the model's default. */
export interface Sampling {
  temperature: number | null;
  maxTokens: number | null;
}

const KEY = "pgw-chat-sampling";

export function loadSampling(): Sampling {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Sampling>;
    const t = typeof v.temperature === "number" && v.temperature >= 0 && v.temperature <= 2 ? v.temperature : null;
    const m = typeof v.maxTokens === "number" && Number.isInteger(v.maxTokens) && v.maxTokens >= 1 ? v.maxTokens : null;
    return { temperature: t, maxTokens: m };
  } catch {
    return { temperature: null, maxTokens: null };
  }
}

export function saveSampling(s: Sampling): void {
  try {
    if (s.temperature === null && s.maxTokens === null) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // storage blocked: the choice lasts for this tab
  }
}

interface Props {
  info: Info;
  /** The conversation's instructions (system prompt). */
  instructions: string;
  onInstructions(text: string): void;
  sampling: Sampling;
  onSampling(s: Sampling): void;
  /** Present when a conversation is open. */
  onExport?(format: "md" | "json"): void;
  onClose(): void;
}

/** Chat options: instructions for this conversation, export, and the advanced drawer (temperature, answer length). */
export function OptionsPanel({ info, instructions, onInstructions, sampling, onSampling, onExport, onClose }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState(instructions);
  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) {
      if (typeof d.showModal === "function") d.showModal();
      else d.setAttribute("open", "");
    }
  }, []);
  const maxInstr = info.limits.max_instructions_chars ?? 8000;
  const limit = info.limits.max_tokens_limit ?? 8192;
  const close = () => {
    if (text.trim() !== instructions.trim()) onInstructions(text.trim());
    onClose();
  };
  const temp = sampling.temperature;
  return (
    <dialog ref={ref} className="privacy settings" aria-labelledby="options-title" onClose={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}>
      <div className="privacy-inner">
        <div className="privacy-head">
          <h2 id="options-title">Chat options</h2>
          <button type="button" className="icon-btn" onClick={close} aria-label="Close">
            <IconClose />
          </button>
        </div>
        <section className="settings-section" aria-labelledby="instructions-title">
          <h3 id="instructions-title">Instructions for this chat</h3>
          <p className="settings-text">
            How the assistant should behave in this conversation: a role, a tone, a format. Sent with every message of
            this chat, encrypted like the rest.
          </p>
          <textarea className="field" aria-label="Instructions for this chat" rows={5} maxLength={maxInstr} value={text}
            placeholder="For example: You are a careful analyst. Answer briefly and name the page you rely on."
            onChange={(e) => setText(e.target.value)} />
        </section>
        <section className="settings-section" aria-labelledby="export-title">
          <h3 id="export-title">Export</h3>
          <p className="settings-text">Save this conversation as a file. It is written by this page; nothing is sent anywhere.</p>
          <div className="btn-row">
            <button type="button" className="btn" disabled={!onExport} onClick={() => onExport?.("md")}>
              <IconDownload />
              Markdown
            </button>
            <button type="button" className="btn" disabled={!onExport} onClick={() => onExport?.("json")}>
              <IconDownload />
              JSON
            </button>
          </div>
        </section>
        <details className="settings-section advanced">
          <summary>Advanced</summary>
          <label className="settings-toggle">
            <input type="checkbox" checked={temp !== null}
              onChange={(e) => onSampling({ ...sampling, temperature: e.target.checked ? 0.7 : null })} />
            <span>Set the temperature</span>
          </label>
          <p className="settings-text">
            Lower is more predictable, higher more varied. Off: the model&rsquo;s own default.
          </p>
          {temp !== null ? (
            <div className="range-row">
              <input type="range" min={0} max={2} step={0.1} value={temp} aria-label="Temperature"
                onChange={(e) => onSampling({ ...sampling, temperature: Number(e.target.value) })} />
              <output>{temp.toFixed(1)}</output>
            </div>
          ) : null}
          <label className="field-label" htmlFor="max-tokens">
            Longest answer, in tokens
          </label>
          <input id="max-tokens" className="field field-number" type="number" min={1} max={limit} step={1}
            value={sampling.maxTokens ?? info.limits.max_tokens}
            onChange={(e) => {
              const n = Math.round(Number(e.target.value));
              onSampling({ ...sampling, maxTokens: Number.isFinite(n) && n >= 1 ? Math.min(n, limit) : null });
            }} />
          <p className="settings-text">
            An answer stops at this length (1 to {count(limit)}; the default here is {count(info.limits.max_tokens)}).
            {info.limits.document_tokens
              ? ` A message can bring about ${count(info.limits.document_tokens)} tokens of attached documents; larger ones are searched for the passages closest to your question.`
              : ""}
          </p>
        </details>
      </div>
    </dialog>
  );
}
