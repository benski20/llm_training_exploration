// Where plaintext lives, in the user's words. `pgw chat` runs on the user's own computer; on an endpoint the app runs
// on a server in the customer's own account and this browser shows it. Every privacy sentence of the page names the
// right place: saying "this computer" about a server would be untrue.

import type { Deployment } from "../api/types";

let deployment: Deployment = "local";

export function setDeployment(d: Deployment | undefined): void {
  deployment = d === "endpoint" ? "endpoint" : "local";
}

export function isEndpoint(): boolean {
  return deployment === "endpoint";
}

/** "this computer" or "your server". */
export function here(): string {
  return deployment === "endpoint" ? "your server" : "this computer";
}

/** "on this computer" / "on your own server", for sentences about where things are kept. */
export function onHere(): string {
  return deployment === "endpoint" ? "on your own server" : "on this computer";
}

/** The program that holds the conversation. */
export function program(): string {
  return deployment === "endpoint" ? "the PGW endpoint" : "pgw chat";
}

/** True when the page was loaded without TLS from somewhere other than this machine: everything typed here, the
 * sign-in token included, crosses the network in the clear. */
export function unencrypted(loc: Pick<Location, "protocol" | "hostname"> = window.location): boolean {
  if (loc.protocol !== "http:") return false;
  const h = loc.hostname;
  return !(h === "localhost" || h === "127.0.0.1" || h === "[::1]" || h === "::1");
}
