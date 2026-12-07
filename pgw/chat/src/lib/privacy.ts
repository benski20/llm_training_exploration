// What the privacy indicator and screen say. Every line must be true right now for this app: plaintext exists only
// on this computer (the client library runs in the `pgw chat` process here); the GPU service computes on data that
// was encrypted here with one-time masks, and never holds the masks (the keys); every GPU result passes an integrity
// check here. We never claim more (the provider computes on the encrypted data, it does not merely relay it, so this
// is not the encryption of a messenger) and we name what the provider does see (metadata).

import type { Info, Status } from "../api/types";
import { here, isEndpoint, isPreview, onHere, program } from "./place";

export type Tone = "ok" | "info" | "warn" | "bad";

export interface Fact {
  id: string;
  tone: Tone;
  title: string;
  detail: string;
}

export function indicator(info: Info | null, st: Status | null): { tone: Tone; label: string; detail: string } {
  if (info?.demo) return { tone: "warn", label: "Demo", detail: "Canned answers: no model and no GPU are used." };
  if (st?.phase === "blocked") return { tone: "bad", label: "Paused", detail: "An integrity check failed." };
  if (st && st.integrity_failures > 0)
    return { tone: "bad", label: "Check failed", detail: "A GPU result failed its integrity check and was discarded." };
  const n = st?.verified_requests ?? 0;
  return {
    tone: "ok",
    label: "Encrypted",
    detail: isPreview()
      ? "The GPU computes on encrypted data; this preview\u2019s client server sees your text"
      : n > 0
        ? `${n} answer${n === 1 ? "" : "s"} verified this session`
        : `Encrypted ${onHere()}; plaintext stays here`,
  };
}

export function facts(info: Info, st: Status | null): Fact[] {
  const s = info.settings;
  const out: Fact[] = [];
  if (info.demo)
    out.push({
      id: "demo",
      tone: "warn",
      title: "Demo mode",
      detail: "Answers are canned text from this app. No model runs and nothing is sent to a GPU.",
    });
  if (isPreview())
    out.push({
      id: "device",
      tone: "warn",
      title: "This preview\u2019s client server sees your text",
      detail:
        "This is a public preview: the client for it runs on our server, not on your machine. Prompts, answers and " +
        "attached documents are plaintext on that server and in this browser tab, so use test data only. In a real " +
        "deployment the client runs on your own machine and holds the keys, and no server of ours receives your text.",
    });
  else out.push({
    id: "device",
    tone: "ok",
    title: isEndpoint() ? "Your words stay on your own server" : "Your words stay on this computer",
    detail: isEndpoint()
      ? "Prompts, answers, attached documents, the model's working memory and its sampling exist only on the server in " +
        "your own account that runs this page, and in this browser tab. The connection between the two is yours " +
        "(your network, your certificate). No server of the GPU provider receives them."
      : "Prompts, answers, attached documents, the model's working memory and its sampling exist only in the pgw chat " +
        "process on this computer and in this browser tab. No server of ours receives them.",
  });
  out.push({
    id: "masked",
    tone: "ok",
    title: "The GPU computes on encrypted data",
    detail:
      `Every layer's input is encrypted with a fresh one-time mask before it leaves ${here()}` +
      (s.mask_scheme ? ` (mask scheme ${s.mask_scheme})` : "") +
      ". The masks are the keys, and the GPU service never holds them. It computes on the encrypted values and " +
      "cannot recover your text from them." +
      (isPreview() ? " In this preview the masks are held by the preview\u2019s client server, not by you." : ""),
  });
  const ms = st?.mask_stock;
  if (ms && ms.capacity)
    out.push({
      id: "masks",
      tone: "info",
      title:
        ms.ready === null
          ? `Encryption masks: up to ${ms.capacity.toLocaleString("en-US")} kept ready`
          : `Encryption masks ready: ${ms.ready.toLocaleString("en-US")} of ${ms.capacity.toLocaleString("en-US")}`,
      detail:
        "Every token of a prompt or an answer uses one one-time mask, and no mask is used twice. " +
        (ms.stream
          ? "A long message takes its masks as they are made, so the stock does not limit its length" +
            (ms.prompt_tokens_max ? ` (the model reads up to ${ms.prompt_tokens_max.toLocaleString("en-US")} tokens). ` : ". ")
          : ms.prompt_tokens_max
            ? `With a full stock one message can bring about ${ms.prompt_tokens_max.toLocaleString("en-US")} tokens. `
            : "") +
        `More are made ${onHere()} in the background whenever no answer is being written` +
        (ms.waiting ? "; a message is waiting for its masks now." : "."),
    });
  const n = st?.verified_requests ?? 0;
  const bad = st?.integrity_failures ?? 0;
  out.push({
    id: "verified",
    tone: bad > 0 ? "bad" : "ok",
    title: bad > 0 ? `${bad} result${bad === 1 ? "" : "s"} failed a check` : "Every GPU result is integrity-checked",
    detail:
      (bad > 0
        ? "A result that fails its check is discarded and the model pauses; nothing unverified is shown. "
        : "") +
      `Each result passes a cryptographic integrity check ${onHere()} (Freivalds' test and range checks) before it is decrypted and used. ` +
      `${n} answer${n === 1 ? "" : "s"} verified since ${program()} started.`,
  });
  out.push({
    id: "metadata",
    tone: "info",
    title: "What the GPU service can see",
    detail:
      "Which model you use, how many tokens each request has, when you send them and how much traffic they make. " +
      (s.usage_reports
        ? "The app also sends it a short record per request with these same counts and whether every check passed, never any text."
        : "Usage records are off."),
  });
  const pc = st?.prefix_cache ?? s.prefix_cache === "on";
  out.push({
    id: "prefix",
    tone: pc ? "warn" : "info",
    title: pc ? "Conversation reuse is on" : "Conversation reuse is off",
    detail: pc
      ? `Earlier turns are kept in memory ${onHere()} and not sent again, so answers start sooner. The GPU service ` +
        "can then tell that a request continued an earlier one and roughly how long the conversation is. It sees no more text."
      : "Each turn sends the whole conversation again (encrypted). Turning reuse on (pgw chat --prefix-cache on) is faster " +
        "for long chats, but lets the GPU service tell that two requests belong to one conversation.",
  });
  if (s.speculation && s.speculation !== "off")
    out.push({
      id: "spec",
      tone: "info",
      title: "Speculative decoding is on",
      detail:
        `A small draft model ${onHere()} guesses several tokens; the GPU checks them in one pass. Answers are ` +
        "identical, and the GPU service sees the same number of passes whatever the guesses.",
    });
  if (isPreview())
    out.push({
      id: "history",
      tone: "info",
      title: "History is kept in memory for this browser session only",
      detail:
        "Conversations and the text of attached documents are kept in the memory of the preview\u2019s client server, " +
        "separately for each browser session, and are never written to its disk. Other visitors cannot list or open " +
        "them. They are dropped when you sign out, when the session ends or when the server restarts. The original " +
        "files are never kept.",
    });
  else out.push({
    id: "history",
    tone: "info",
    title: info.history.persistent ? `History is saved ${onHere()}` : "History is not saved",
    detail: info.history.persistent
      ? `Conversations and the text of attached documents are files readable only by ${isEndpoint() ? "the endpoint's service account" : "your user account"}${info.history.location ? ` in ${info.history.location}` : ""}. ` +
        "They are protected by the disk's encryption, not by an extra password. Delete any conversation from the " +
        "sidebar; its documents go with it. The original files are never kept." +
        (isEndpoint() ? " Everyone who signs in to this endpoint with its access token sees the same conversations." : "")
      : `Conversations live in memory and disappear when ${program()} stops.`,
  });
  return out;
}

/** The plain-language line under an answer while tokens are slow to arrive. */
export function slowHint(tripsPerToken: number | undefined): string {
  const t = tripsPerToken ?? 113;
  return `Each token takes about ${t} encrypted round trips to the GPU, so answers arrive slowly over long distances.`;
}
