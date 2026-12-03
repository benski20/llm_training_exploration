import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { FileChip } from "./Composer";
import { waitingLine, type Live } from "./Thread";

const LIVE: Live = { text: "", tokens: 0, startedAt: 0, firstAt: null, lastAt: null, rate: null };

describe("waiting for encryption masks", () => {
  it("says how many of the masks a message needs are ready", () => {
    expect(waitingLine({ ...LIVE, wait: { have: 1200, need: 5557 } }, 0)).toBe(
      "Preparing encryption masks: 1,200 of 5,557",
    );
    expect(waitingLine({ ...LIVE, wait: null }, 0)).toBe("Computing on encrypted data");
    expect(waitingLine(LIVE, 5)).toBe("Waiting for the GPU");
  });
  it("says how much of a long prompt is read, before anything else", () => {
    const reading = { done: 2400, total: 6000 };
    expect(waitingLine({ ...LIVE, reading }, 9, true)).toBe("Reading your document: 40%");
    expect(waitingLine({ ...LIVE, reading }, 0)).toBe("Reading your message: 40%");
    expect(waitingLine({ ...LIVE, reading: { done: 7000, total: 6000 } }, 0, true)).toBe("Reading your document: 100%");
    expect(waitingLine({ ...LIVE, reading: null, wait: { have: 1, need: 2 } }, 0)).toBe(
      "Preparing encryption masks: 1 of 2",
    );
  });
  it("shows the server's own words on a document the masks cut, instead of the usual note", () => {
    const note = "Right now a message can bring about 1,200 tokens (roughly 900 words) of documents.";
    render(<FileChip f={{ key: "f1", name: "report.pdf", state: "ready", fits: false, budget: 1200, note }} />);
    expect(screen.getByTestId("file-chip-masks").textContent).toBe(note);
    expect(screen.queryByText(/Larger than the/)).toBeNull();
  });
});
