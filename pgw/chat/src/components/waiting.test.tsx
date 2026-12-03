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
  it("shows the server's own words on a document the masks cut, instead of the usual note", () => {
    const note = "Right now a message can bring about 1,200 tokens (roughly 900 words) of documents.";
    render(<FileChip f={{ key: "f1", name: "report.pdf", state: "ready", fits: false, budget: 1200, note }} />);
    expect(screen.getByTestId("file-chip-masks").textContent).toBe(note);
    expect(screen.queryByText(/Larger than the/)).toBeNull();
  });
});
