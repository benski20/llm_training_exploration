// Public preview mode (`pgw sdk serve --chat-preview`): the client runs on OUR server, which sees the visitor's text.
// The page must say so on every screen and must not keep any sentence that says plaintext stays with the visitor.
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { App } from "./App";
import type { Info, Status } from "./api/types";
import { PREVIEW_NOTICE, here, onHere, program, setDeployment } from "./lib/place";
import { facts, indicator } from "./lib/privacy";
import { installMock } from "./mock";

const NOTICE =
  "Public preview: the client for this preview runs on our server, so use test data only. " +
  "In a real deployment the client runs on your own machine and holds the keys.";
const TRUTH = "The GPU computed on encrypted data and never saw the text; this preview’s client server did.";
// what must never be said (or implied) in a preview, and what must never be said anywhere
const UNTRUE = /Plaintext never le|plaintext stays|Your words stay|on your own server|this computer|your server/;
const BANNED = /end-to-end|e2e|homomorphic|FHE|zero.knowledge|provably|certified|audited/i;

describe("public preview", () => {
  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
  });
  afterEach(() => {
    cleanup();
    setDeployment("local");
    window.history.replaceState(null, "", "/");
  });

  it("shows the notice and honest wording on the sign-in screen", async () => {
    window.history.replaceState(null, "", "/?preview=1&state=signin");
    installMock(globalThis as unknown as Window & typeof globalThis);
    render(<App />);
    expect(await screen.findByText("Open the preview")).toBeTruthy();
    expect(screen.getByTestId("preview-banner").textContent).toBe(NOTICE);
    expect(screen.getByText(/runs on our server, which sees what you type/)).toBeTruthy();
    expect(screen.queryByText(/runs on your own server/)).toBeNull();
    expect(screen.queryByText(/AccessTokenSecret/)).toBeNull();
    expect(document.body.textContent).not.toMatch(UNTRUE);
  });

  it("keeps the notice at the top of the chat, with nothing to dismiss it", async () => {
    window.history.replaceState(null, "", "/?preview=1");
    installMock(globalThis as unknown as Window & typeof globalThis);
    render(<App />);
    await screen.findByText("What’s on your mind?");
    const banner = screen.getByTestId("preview-banner");
    expect(banner.textContent).toBe(NOTICE);
    expect(banner.textContent).toBe(PREVIEW_NOTICE);
    expect(within(banner).queryByRole("button")).toBeNull(); // not dismissable
    expect(banner.parentElement?.firstElementChild).toBe(banner); // above everything else
    expect(screen.getByText(/In this preview the client runs on our server, which does: use test data only/)).toBeTruthy();
    expect(screen.getByText("Chats are kept in memory for this browser session only.")).toBeTruthy();
    expect(screen.queryByText(/History is off/)).toBeNull();
    expect(document.body.textContent).not.toMatch(UNTRUE);
  });

  it("says under the composer and under an answer what stays true: the GPU never saw the text, our server did", async () => {
    window.history.replaceState(null, "", "/?preview=1");
    installMock(globalThis as unknown as Window & typeof globalThis);
    render(<App />);
    await screen.findByText("What’s on your mind?");
    const box = screen.getByLabelText("Message") as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "Who can read this?" } });
    fireEvent.keyDown(box, { key: "Enter" });
    const tag = await waitFor(() => screen.getByText("Computed on encrypted data"), { timeout: 15000 });
    expect(screen.getByText(`Answers can be wrong. ${TRUTH}`)).toBeTruthy();
    expect(tag.getAttribute("title")).toBe(`${TRUTH} Every GPU result passed its integrity check there before use.`);
    expect(tag.getAttribute("title")).not.toMatch(/never left/);
    expect(screen.getByTestId("preview-banner").textContent).toBe(NOTICE); // still there
    // the page's own words (the mock's canned answer is the model talking, not the page)
    expect(document.querySelector(".dock")?.textContent).not.toMatch(UNTRUE);
    expect(document.querySelector(".topbar")?.textContent).not.toMatch(UNTRUE);
  }, 30000);

  it("tells the truth on the privacy screen, about the text and about the history", async () => {
    window.history.replaceState(null, "", "/?preview=1");
    installMock(globalThis as unknown as Window & typeof globalThis);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Show privacy details/ }));
    await screen.findByText("What is true right now");
    expect(screen.getByText("This preview’s client server sees your text")).toBeTruthy();
    expect(screen.getByText("History is kept in memory for this browser session only")).toBeTruthy();
    expect(screen.getByText("The GPU computes on encrypted data")).toBeTruthy();
    expect(screen.queryByText(/Your words stay/)).toBeNull();
    expect(screen.queryByText(/History is not saved|History is saved/)).toBeNull();
    const dialog = screen.getByRole("dialog");
    expect(dialog.textContent).not.toMatch(UNTRUE);
    expect(dialog.textContent).not.toMatch(BANNED);
  });

  it("offers no connection check and no alternatives", async () => {
    window.history.replaceState(null, "", "/?preview=1");
    installMock(globalThis as unknown as Window & typeof globalThis);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Settings and connection check" }));
    await screen.findByText("Not available in the public preview.");
    expect(screen.queryByRole("button", { name: "Check my connection" })).toBeNull();
    expect((screen.getByLabelText("Show alternatives") as HTMLInputElement).disabled).toBe(true);
  });

  it("is absent outside a preview, where the wording is as before", async () => {
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", "mock-token-0123456789abcdef0123456789abcdef");
    window.history.replaceState(null, "", "/?c=c_000000000000000000000003");
    render(<App />);
    await screen.findByText(/Pick a random vector/);
    expect(screen.queryByTestId("preview-banner")).toBeNull();
    expect(screen.getByText("Answers can be wrong. Plaintext never leaves this computer.")).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/preview/i);
  });
});

describe("preview wording (the words every sentence about a place is built from)", () => {
  afterEach(() => setDeployment("local"));

  const INFO = {
    demo: false,
    preview: true,
    version: "0.1.0",
    settings: { mask_scheme: "pks-v3", prefix_cache: "auto", speculation: "off", usage_reports: true, factory_weights: "pack", masked_head: "auto" },
    history: { persistent: false, location: null, scope: "session" },
  } as unknown as Info;
  const ST = {
    verified_requests: 2, integrity_failures: 0, prefix_cache: true, phase: "ready",
    mask_stock: { ready: 1200, capacity: 32896, prompt_tokens_max: 32880, slots_per_s: 18, waiting: null },
  } as unknown as Status;

  it("names the preview's client server, never the visitor's machine", () => {
    setDeployment("endpoint", true);
    expect([here(), onHere(), program()]).toEqual([
      "the preview’s client server", "on the preview’s client server", "the preview’s client server",
    ]);
    const all = facts(INFO, ST);
    const text = all.map((f) => `${f.title} ${f.detail}`).join(" ") + " " + indicator(INFO, ST).detail;
    expect(text).not.toMatch(UNTRUE);
    expect(text).not.toMatch(BANNED);
    expect(all.find((f) => f.id === "device")).toMatchObject({ tone: "warn", title: "This preview’s client server sees your text" });
    expect(all.find((f) => f.id === "device")?.detail).toMatch(/use test data only/);
    expect(all.find((f) => f.id === "history")?.title).toBe("History is kept in memory for this browser session only");
    expect(all.find((f) => f.id === "history")?.detail).toMatch(/never written to its disk/);
    expect(all.find((f) => f.id === "masked")?.detail).toMatch(/masks are held by the preview’s client server, not by you/);
    expect(indicator(INFO, ST)).toEqual({
      tone: "ok", label: "Encrypted",
      detail: "The GPU computes on encrypted data; this preview’s client server sees your text",
    });
  });

  it("goes back to the usual words when the page is not a preview", () => {
    setDeployment("endpoint");
    expect([here(), onHere()]).toEqual(["your server", "on your own server"]);
    setDeployment("local");
    expect([here(), onHere(), program()]).toEqual(["this computer", "on this computer", "pgw chat"]);
    expect(facts({ ...INFO, preview: false }, ST).find((f) => f.id === "device")?.title).toBe("Your words stay on this computer");
  });
});
