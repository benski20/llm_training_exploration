import { useEffect, useRef, type ClipboardEvent, type FormEvent, type KeyboardEvent } from "react";
import type { DocumentInfo } from "../api/types";
import { count, documentFigures } from "../lib/format";
import { onHere } from "../lib/place";
import { IconArrowUp, IconClip, IconClose, IconFile, IconStop } from "./Icons";

/** A file the user attached to the message being written. */
export interface Pending {
  key: string;
  name: string;
  state: "reading" | "ready" | "error";
  doc?: DocumentInfo;
  /** false: larger than the document budget, so only the passages closest to the question will be used. */
  fits?: boolean;
  budget?: number;
  /** The server's own words when the stock of encryption masks is what cuts the document. */
  note?: string;
  error?: string;
}

interface Props {
  value: string;
  onChange(v: string): void;
  onSend(): void;
  onStop(): void;
  streaming: boolean;
  disabled: boolean;
  hint: string | null;
  maxChars: number;
  autoFocus?: boolean;
  /** Attachments: absent when the server reads no documents. */
  files?: Pending[];
  onFiles?(files: File[]): void;
  onRemoveFile?(key: string): void;
  /** `accept` of the file picker (".pdf,.docx,..."). */
  accept?: string;
  /** The last message is being edited (the composer holds its text). */
  editing?: boolean;
  onCancelEdit?(): void;
}

export function FileChip({ f, onRemove }: { f: Pending; onRemove?(): void }) {
  const d = f.doc;
  return (
    <div className={`file-chip is-${f.state}`} data-testid="file-chip">
      {f.state === "reading" ? <span className="spinner" aria-hidden="true" /> : <IconFile />}
      <span className="file-chip-text">
        <span className="file-chip-name" title={f.name}>
          {f.name}
        </span>
        <span className="file-chip-meta" role={f.state === "error" ? "alert" : undefined}>
          {f.state === "reading" ? `Reading ${onHere()}…` : f.state === "error" ? f.error : d ? documentFigures(d) : ""}
        </span>
        {f.state === "ready" && d?.note ? <span className="file-chip-note">{d.note}</span> : null}
        {f.state === "ready" && f.note ? (
          <span className="file-chip-note" data-testid="file-chip-masks">{f.note}</span>
        ) : f.state === "ready" && f.fits === false ? (
          <span className="file-chip-note">
            Larger than the {count(f.budget ?? 0)} tokens a message can bring: the passages closest to your question
            will be used.
          </span>
        ) : null}
      </span>
      {onRemove ? (
        <button type="button" className="icon-btn subtle" aria-label={`Remove ${f.name}`} onClick={onRemove}>
          <IconClose />
        </button>
      ) : null}
    </div>
  );
}

export function Composer(p: Props) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    // grow with the text up to a few lines (rows attribute: no inline style)
    const lines = Math.min(10, Math.max(1, p.value.split("\n").length + Math.floor(p.value.length / 90)));
    el.rows = lines;
  }, [p.value]);
  useEffect(() => {
    if (p.autoFocus) ref.current?.focus();
  }, [p.autoFocus, p.editing]);
  const files = p.files ?? [];
  const busy = files.some((f) => f.state === "reading");
  const broken = files.some((f) => f.state === "error");
  const canSend = !p.streaming && !p.disabled && !busy && !broken && p.value.trim().length > 0 && p.value.length <= p.maxChars;
  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (canSend) p.onSend();
  };
  const key = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    } else if (e.key === "Escape" && p.editing && !p.streaming) {
      p.onCancelEdit?.();
    }
  };
  const paste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const got = Array.from(e.clipboardData?.files ?? []);
    if (got.length && p.onFiles) {
      e.preventDefault();
      p.onFiles(got);
    }
  };
  const hint = busy
    ? "Reading the file…"
    : broken
      ? "Remove the file that could not be read."
      : p.files && files.length === 0 && !p.hint
        ? null
        : p.hint;
  return (
    <form className="composer" onSubmit={submit}>
      <div className={`composer-box${p.editing ? " is-editing" : ""}`}>
        {p.editing ? (
          <div className="composer-edit">
            <span>Editing your last message</span>
            <button type="button" className="link-btn" onClick={p.onCancelEdit}>
              Cancel
            </button>
          </div>
        ) : null}
        {files.length ? (
          <div className="file-chips" aria-label="Attached files">
            {files.map((f) => (
              <FileChip key={f.key} f={f} onRemove={p.onRemoveFile ? () => p.onRemoveFile?.(f.key) : undefined} />
            ))}
          </div>
        ) : null}
        <textarea
          ref={ref}
          value={p.value}
          onChange={(e) => p.onChange(e.target.value)}
          onKeyDown={key}
          onPaste={paste}
          placeholder={files.length ? "Ask about the attached files" : "Message PGW Chat"}
          aria-label="Message"
          rows={1}
          maxLength={p.maxChars}
        />
        <div className="composer-row">
          {p.onFiles ? (
            <>
              <input ref={picker} type="file" multiple className="visually-hidden" tabIndex={-1} aria-hidden="true"
                accept={p.accept} data-testid="file-input"
                onChange={(e) => {
                  const got = Array.from(e.target.files ?? []);
                  e.target.value = "";
                  if (got.length) p.onFiles?.(got);
                }} />
              <button type="button" className="icon-btn attach-btn" aria-label="Attach files" title="Attach files (or drop or paste them)"
                disabled={p.streaming} onClick={() => picker.current?.click()}>
                <IconClip />
              </button>
            </>
          ) : null}
          <span className="composer-hint">{hint}</span>
          {p.streaming ? (
            <button type="button" className="send-btn is-stop" onClick={p.onStop} aria-label="Stop generating" title="Stop (Esc)">
              <IconStop />
            </button>
          ) : (
            <button type="submit" className="send-btn" disabled={!canSend} aria-label={p.editing ? "Send edited message" : "Send message"}>
              <IconArrowUp />
            </button>
          )}
        </div>
      </div>
    </form>
  );
}
