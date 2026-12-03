import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { App } from "./App";
import { installMock } from "./mock";

const TOKEN = "mock-token-0123456789abcdef0123456789abcdef";

describe("App (mock server)", () => {
  beforeEach(() => {
    sessionStorage.clear();
    window.history.replaceState(null, "", "/");
  });

  it("asks for the terminal link when the tab has no token", async () => {
    installMock(globalThis as unknown as Window & typeof globalThis);
    render(<App />);
    expect(await screen.findByText("Open PGW Chat from your terminal")).toBeTruthy();
  });

  it("sends a message, streams a private, verified answer and lists the chat", async () => {
    installMock(globalThis as unknown as Window & typeof globalThis);
    window.history.replaceState(null, "", `/#token=${TOKEN}`);
    render(<App />);
    expect(window.location.hash).toBe(""); // the token left the address bar
    await screen.findByText("What’s on your mind?");
    await screen.findByText("Encrypted");
    const box = screen.getByLabelText("Message") as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "How private is this?" } });
    fireEvent.keyDown(box, { key: "Enter" });
    await screen.findByText("How private is this?");
    await waitFor(() => expect(screen.getAllByText(/The encryption keeps your words/).length).toBeGreaterThan(0), { timeout: 8000 });
    await waitFor(() => expect(screen.getByText("Computed on encrypted data")).toBeTruthy(), { timeout: 15000 });
    expect(screen.getByText(/tok\/s/)).toBeTruthy();
    expect(window.location.pathname).toBe("/"); // the open chat is named in the query, the path never changes
    expect(window.location.search).toMatch(/^\?c=c_/);
    const nav = screen.getByRole("navigation");
    await waitFor(() => expect(within(nav).getByText("How private is this?")).toBeTruthy());
  }, 30000);

  it("shows first-run setup progress and holds sending until it is ready", async () => {
    window.history.replaceState(null, "", "/?state=setup");
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    await screen.findByText("Setting up encrypted inference");
    expect(screen.getByText("42%")).toBeTruthy();
    expect(screen.getByText("about 6 min left")).toBeTruthy();
    const box = screen.getByLabelText("Message") as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "hello" } });
    expect((screen.getByLabelText("Send message") as HTMLButtonElement).disabled).toBe(true);
  });

  it("says \"Preparing encryption masks\" once, not as heading and again as its first words", async () => {
    window.history.replaceState(null, "", "/?state=preparing");
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    await screen.findByText("The background mask factory is making the next batch.");
    expect(screen.getAllByText(/Preparing encryption masks/)).toHaveLength(1);
  });

  it("shows the stalled provider state", async () => {
    window.history.replaceState(null, "", "/?state=stalled");
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    await screen.findByText("Provider unreachable");
    expect(screen.getByText(/resumes by itself/)).toBeTruthy();
  });

  it("opens the privacy screen with what is true now", async () => {
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /Show privacy details/ }));
    await screen.findByText("What is true right now");
    expect(screen.getByText("Your words stay on this computer")).toBeTruthy();
    expect(screen.getByText("The GPU computes on encrypted data")).toBeTruthy();
    expect(screen.getByText("What the GPU service can see")).toBeTruthy();
  });

  it("runs the line check only on click and shows the report", async () => {
    installMock(globalThis as unknown as Window & typeof globalThis);
    const calls: string[] = [];
    const mocked = globalThis.fetch;
    globalThis.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push(String(input instanceof Request ? input.url : input));
      return mocked(input, init);
    };
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Settings and connection check" }));
    const btn = await screen.findByRole("button", { name: "Check my connection" });
    expect(calls.some((u) => u.includes("/api/linecheck"))).toBe(false); // never on its own
    fireEvent.click(btn);
    expect(await screen.findByText(/Measuring idle and loaded round trips/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Checking…" }) as HTMLButtonElement).disabled).toBe(true);
    const report = await screen.findByTestId("linecheck-report");
    expect(calls.filter((u) => u.includes("/api/linecheck")).length).toBe(1);
    expect(within(report).getByLabelText("Bufferbloat grade D")).toBeTruthy();
    expect(within(report).getByText("18 ms")).toBeTruthy(); // idle
    expect(within(report).getByText("95 ms")).toBeTruthy(); // under load (the worse direction)
    expect(within(report).getByText("412 Mbit/s")).toBeTruthy();
    expect(within(report).getByText("39 Mbit/s")).toBeTruthy();
    expect(within(report).getByText("Wi-Fi")).toBeTruthy();
    expect(within(report).getByText("about 0.31 tok/s")).toBeTruthy();
    expect(within(report).getByText(/Enable SQM/)).toBeTruthy();
    globalThis.fetch = mocked;
  });

  it("shows a failed line check", async () => {
    window.history.replaceState(null, "", "/?linecheck=fail");
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Settings and connection check" }));
    fireEvent.click(await screen.findByRole("button", { name: "Check my connection" }));
    expect(await screen.findByText("The line check failed")).toBeTruthy();
    expect(screen.getByText(/ConnectionRefusedError/)).toBeTruthy();
    expect(screen.queryByTestId("linecheck-report")).toBeNull();
  });

  it("is off by default, then regenerates alternatives and flips between them", async () => {
    localStorage.clear();
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    window.history.replaceState(null, "", "/?c=c_000000000000000000000003");
    render(<App />);
    await screen.findByText(/Pick a random vector/);
    expect(screen.queryByRole("button", { name: /alternatives/ })).toBeNull(); // default off
    fireEvent.click(screen.getByRole("button", { name: "Settings and connection check" }));
    const toggle = (await screen.findByLabelText("Show alternatives")) as HTMLInputElement;
    expect(toggle.checked).toBe(false);
    fireEvent.click(toggle);
    fireEvent.click(screen.getByRole("radio", { name: "2 versions" }));
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(await screen.findByRole("button", { name: "Show 2 alternatives" }));
    await waitFor(() => expect(screen.getByText("Computed on encrypted data")).toBeTruthy(), { timeout: 15000 });
    expect(screen.getByText(/One way to put it/)).toBeTruthy();
    expect(screen.getByText("1 / 2")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Next version" }));
    expect(await screen.findByText(/Another take/)).toBeTruthy();
    expect(screen.getByText("2 / 2")).toBeTruthy();
    expect(screen.queryByText(/One way to put it/)).toBeNull();
    expect(localStorage.getItem("pgw-chat-alternatives")).toBe("2");
    localStorage.clear();
  }, 30000);

  it("deletes a conversation after confirmation", async () => {
    installMock(globalThis as unknown as Window & typeof globalThis);
    sessionStorage.setItem("pgw-chat-token", TOKEN);
    render(<App />);
    const nav = await screen.findByRole("navigation");
    await within(nav).findByText("Explain Freivalds' algorithm simply");
    fireEvent.click(within(nav).getByLabelText("Delete Explain Freivalds' algorithm simply"));
    fireEvent.click(within(nav).getByText("Delete"));
    await waitFor(() => expect(within(nav).queryByText("Explain Freivalds' algorithm simply")).toBeNull());
  });
});
