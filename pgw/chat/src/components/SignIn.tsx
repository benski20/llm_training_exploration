import { useState, type FormEvent } from "react";
import { ApiError, api } from "../api/client";
import type { SessionInfo } from "../api/types";
import { unencrypted } from "../lib/place";
import { IconWarn, Mark } from "./Icons";

/** Shown on a page that was loaded without TLS from another machine. */
export function InsecureBanner() {
  if (!unencrypted()) return null;
  return (
    <div className="insecure-banner" role="alert" data-testid="insecure-banner">
      <IconWarn />
      <span>
        This connection is not encrypted. Everything you type here, the access token included, can be read on the
        network between you and your server. Use it for tests only; add a certificate to the endpoint for real work.
      </span>
    </div>
  );
}

/** The sign-in of an endpoint's chat: the access token, once. The page does not keep it; the server answers with a
 * session cookie that scripts cannot read. */
export function SignIn({ onSignedIn, handedOver }: { onSignedIn(s: SessionInfo): void; handedOver?: boolean }) {
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = value.trim();
    if (!t || busy) return;
    setBusy(true);
    setError(null);
    api.login(t).then(
      (s) => {
        setValue("");
        onSignedIn(s);
      },
      (err: unknown) => {
        setBusy(false);
        setError(
          err instanceof ApiError
            ? err.status === 429
              ? "Too many wrong tokens. Wait a few minutes and try again."
              : err.status === 401
                ? "That is not this endpoint's access token."
                : err.message
            : "The endpoint did not answer.",
        );
      },
    );
  };
  return (
    <div className="gate">
      <InsecureBanner />
      <Mark size={36} />
      <h1>Sign in to your chat</h1>
      <p>This chat runs on your own server. What it sends to our GPUs is encrypted there. Enter the endpoint&rsquo;s
        access token to open it.</p>
      {handedOver ? (
        <p className="signin-error" role="alert" data-testid="handoff-failed">
          The access token this browser kept for the endpoint is not accepted here. Enter the endpoint&rsquo;s token.
        </p>
      ) : null}
      <form className="signin" onSubmit={submit}>
        <input type="password" className="field" aria-label="Access token" placeholder="Access token" autoComplete="off"
          autoFocus spellCheck={false} value={value} onChange={(e) => setValue(e.target.value)} />
        <button type="submit" className="btn btn-primary" disabled={busy || !value.trim()}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
      {error ? (
        <p className="signin-error" role="alert">
          {error}
        </p>
      ) : null}
      <p className="signin-note">
        The token is the one your applications use as <code>api_key</code>: in AWS, the secret that the stack&rsquo;s{" "}
        <code>AccessTokenSecret</code> output names. It is sent to your server only and is not stored in this browser.
      </p>
    </div>
  );
}
