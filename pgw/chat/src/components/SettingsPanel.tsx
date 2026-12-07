import { useEffect, useRef, useState } from "react";
import { ApiError, api } from "../api/client";
import type { Info, LineReport } from "../api/types";
import { gradeTone, lineFigures } from "../lib/linecheck";
import { IconClose, IconWarn } from "./Icons";

interface Props {
  info: Info;
  /** 1: off; 2-4: "Show alternatives" regenerates that many variants. */
  alternatives: number;
  onAlternatives(n: number): void;
  onClose(): void;
}

type Check = { state: "idle" } | { state: "running" } | { state: "done"; report: LineReport } | { state: "error"; message: string };

/** The line check: runs only when the button is pressed (it sends probe traffic to the provider for a few seconds). */
export function LineCheck({ available }: { available: boolean }) {
  const [check, setCheck] = useState<Check>({ state: "idle" });
  const run = () => {
    setCheck({ state: "running" });
    api.lineCheck().then(
      (report) => setCheck({ state: "done", report }),
      (e: unknown) =>
        setCheck({
          state: "error",
          message:
            e instanceof ApiError
              ? e.code === "busy"
                ? "A line check is already running."
                : e.message
              : "PGW Chat on this computer did not answer.",
        }),
    );
  };
  const r = check.state === "done" ? check.report : null;
  return (
    <section className="settings-section" aria-labelledby="linecheck-title">
      <h3 id="linecheck-title">Connection</h3>
      <p className="settings-text">
        Measures the round-trip time to the GPU service with and without load, your bandwidth and how many tokens per
        second to expect. It sends test traffic for about ten seconds; nothing about your chats is sent and the
        result stays on this computer.
      </p>
      <button type="button" className="btn" onClick={run} disabled={!available || check.state === "running"}
        aria-busy={check.state === "running"}>
        {check.state === "running" ? "Checking…" : r ? "Check again" : "Check my connection"}
      </button>
      {!available ? <p className="settings-text">The line check is not available in this mode.</p> : null}
      {check.state === "running" ? (
        <p className="settings-text linecheck-running" role="status">
          <span className="spinner" aria-hidden="true" />
          Measuring idle and loaded round trips, download and upload…
        </p>
      ) : null}
      {check.state === "error" ? (
        <div className="notice notice-warn" role="alert">
          <IconWarn />
          <div className="notice-body">
            <div className="notice-title">The line check failed</div>
            <div className="notice-text">{check.message}</div>
          </div>
        </div>
      ) : null}
      {r ? (
        <div className="linecheck" data-testid="linecheck-report">
          <div className={`linecheck-grade is-${gradeTone(r.grade)}`} aria-label={`Bufferbloat grade ${r.grade}`}>
            <span className="linecheck-grade-letter">{r.grade}</span>
            <span className="linecheck-grade-label">Bufferbloat</span>
          </div>
          <dl className="linecheck-figures">
            {lineFigures(r).map(([k, v]) => (
              <div key={k} className="linecheck-figure">
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          {r.advice.length ? (
            <ul className="linecheck-advice">
              {r.advice.map((a) => (
                <li key={a}>{a}</li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

export function SettingsPanel({ info, alternatives, onAlternatives, onClose }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) {
      if (typeof d.showModal === "function") d.showModal();
      else d.setAttribute("open", "");
    }
  }, []);
  const altOk = info.features?.alternatives ?? false;
  const maxAlt = Math.min(4, info.limits.max_alternatives ?? 4);
  const counts = [2, 3, 4].filter((n) => n <= maxAlt);
  return (
    <dialog ref={ref} className="privacy settings" aria-labelledby="settings-title" onClose={onClose}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}>
      <div className="privacy-inner">
        <div className="privacy-head">
          <h2 id="settings-title">Settings</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            <IconClose />
          </button>
        </div>
        {info.preview ? null : <LineCheck available={info.features?.line_check ?? false} />}
        <section className="settings-section" aria-labelledby="alternatives-title">
          <h3 id="alternatives-title">Answers</h3>
          <label className="settings-toggle">
            <input type="checkbox" checked={alternatives > 1} disabled={!altOk}
              onChange={(e) => onAlternatives(e.target.checked ? Math.min(3, maxAlt) : 1)} />
            <span>Show alternatives</span>
          </label>
          <p className="settings-text">
            Adds a button under the last answer that writes several versions of it at once, so you can flip between
            them. The versions are computed together: on a fast connection that takes little longer than one answer.
            The GPU service sees how many versions you asked for.
          </p>
          {!altOk ? (
            <p className="settings-text">
              {info.preview ? "Not available in the public preview." : "Not available with this app\u2019s current settings."}
            </p>
          ) : null}
          {alternatives > 1 ? (
            <div className="segmented" role="radiogroup" aria-label="Number of versions">
              {counts.map((n) => (
                <button key={n} type="button" role="radio" aria-checked={alternatives === n}
                  className={`segmented-btn${alternatives === n ? " is-on" : ""}`} onClick={() => onAlternatives(n)}>
                  {n} versions
                </button>
              ))}
            </div>
          ) : null}
        </section>
      </div>
    </dialog>
  );
}
