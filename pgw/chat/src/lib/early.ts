// Runs before the rest of the app is evaluated (main.tsx imports it first). A page opened with the access token in
// the address's fragment ("#token=...": by `pgw chat`, or by the PGW platform's Chat page for an endpoint) takes the
// token out of the address bar and out of this history entry at once (replaceState), so that nothing that runs or
// loads later, and no bookmark or shared link, can carry it. The fragment itself is never sent to a server.
import { takeTokenFromLocation } from "./token";

let early: string | null = /(?:^#|&)token=/.test(window.location.hash)
  ? takeTokenFromLocation(window.location, window.history)
  : null;

/** The token this page was opened with, once (for a browser whose storage is blocked). */
export function takeEarlyToken(): string | null {
  const t = early;
  early = null;
  return t;
}
