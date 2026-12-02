// Export a conversation as Markdown or JSON. Built in the page from what it already shows and saved through the
// browser's own download: nothing is sent anywhere.

import type { Conversation, Message } from "../api/types";

function stamp(ts: number): string {
  return new Date(ts * 1000).toISOString().replace("T", " ").slice(0, 16) + " UTC";
}

function attachmentsLine(m: Message): string {
  if (!m.attachments?.length) return "";
  return m.attachments.map((a) => `> Attached: ${a.name}${a.notice ? ` (${a.notice})` : ""}`).join("\n") + "\n\n";
}

export function toMarkdown(c: Conversation): string {
  const out = [`# ${c.title || "Conversation"}`, "", `Model: ${c.model ?? "unknown"} · ${stamp(c.created_at)}`, ""];
  if (c.instructions) out.push("## Instructions", "", c.instructions, "");
  for (const m of c.messages) {
    out.push(m.role === "user" ? "## You" : "## Assistant", "");
    if (m.role === "user") out.push(attachmentsLine(m) + m.content, "");
    else out.push(m.content || (m.error ? `_${m.error.title}_` : ""), "");
  }
  return out.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";
}

export function toJSON(c: Conversation): string {
  const msgs = c.messages.map((m) => ({
    role: m.role,
    content: m.content,
    created_at: m.created_at,
    ...(m.model ? { model: m.model } : {}),
    ...(m.status ? { status: m.status } : {}),
    ...(m.usage ? { usage: m.usage } : {}),
    ...(m.attachments?.length
      ? { attachments: m.attachments.map((a) => ({ name: a.name, pages: a.pages, tokens: a.tokens, used: a.mode, notice: a.notice })) }
      : {}),
  }));
  return (
    JSON.stringify(
      { title: c.title, model: c.model, created_at: c.created_at, updated_at: c.updated_at, instructions: c.instructions ?? "", messages: msgs },
      null,
      2,
    ) + "\n"
  );
}

export function fileName(title: string, ext: string): string {
  const stem = (title || "conversation")
    .normalize("NFKD")
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-")
    .slice(0, 60);
  return `${stem || "conversation"}.${ext}`;
}

/** Save `text` as a file through a temporary object URL (same-origin, revoked right after). */
export function download(name: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
