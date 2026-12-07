// Where plaintext lives, in the user's words. `pgw chat` runs on the user's own computer; on an endpoint the app runs
// on a server in the customer's own account and this browser shows it. Every privacy sentence of the page names the
// right place: saying "this computer" about a server would be untrue.
//
// A public preview is a third place: the client runs on OUR server, which therefore sees the visitor's text. No
// sentence may then say or suggest that plaintext stays with the visitor: the place is "the preview's client server".

import type { Deployment } from "../api/types";

let deployment: Deployment = "local";
let preview = false;

export function setDeployment(d: Deployment | undefined, isPreview = false): void {
  deployment = d === "endpoint" ? "endpoint" : "local";
  preview = isPreview;
}

/** A public preview: the client runs on our server, and that server sees the text. */
export function isPreview(): boolean {
  return preview;
}

/** The persistent line at the top of every screen of a public preview. */
export const PREVIEW_NOTICE =
  "Public preview: the client for this preview runs on our server, so use test data only. " +
  "In a real deployment the client runs on your own machine and holds the keys.";

/** What stays true about an answer in a public preview. */
export const PREVIEW_TRUTH = "The GPU computed on encrypted data and never saw the text; this preview\u2019s client server did.";

export function isEndpoint(): boolean {
  return deployment === "endpoint";
}

/** "this computer" or "your server" (a public preview: "the preview's client server"). */
export function here(): string {
  if (preview) return "the preview\u2019s client server";
  return deployment === "endpoint" ? "your server" : "this computer";
}

/** "on this computer" / "on your own server", for sentences about where things are kept. */
export function onHere(): string {
  if (preview) return "on the preview\u2019s client server";
  return deployment === "endpoint" ? "on your own server" : "on this computer";
}

/** The program that holds the conversation. */
export function program(): string {
  if (preview) return "the preview\u2019s client server";
  return deployment === "endpoint" ? "the PGW endpoint" : "pgw chat";
}

/** True when the page was loaded without TLS from somewhere other than this machine: everything typed here, the
 * sign-in token included, crosses the network in the clear. */
export function unencrypted(loc: Pick<Location, "protocol" | "hostname"> = window.location): boolean {
  if (loc.protocol !== "http:") return false;
  const h = loc.hostname;
  return !(h === "localhost" || h === "127.0.0.1" || h === "[::1]" || h === "::1");
}
