import { useState } from "react";
import type { ConversationSummary } from "../api/types";
import { groupOf } from "../lib/format";
import type { ThemePref } from "../lib/theme";
import { IconClose, IconEdit, IconGauge, IconLock, IconLogout, IconMonitor, IconMoon, IconPlus, IconSearch, IconSidebar, IconSun, IconTrash, Mark } from "./Icons";

interface Props {
  open: boolean;
  conversations: ConversationSummary[];
  current: string | null;
  persistent: boolean;
  /** A public preview: chats are kept in memory for this browser session only. */
  preview?: boolean;
  theme: ThemePref;
  /** The search box's text ("" lists everything). */
  query: string;
  onQuery(q: string): void;
  onTheme(t: ThemePref): void;
  onNew(): void;
  onOpen(id: string): void;
  onRename(id: string, title: string): void;
  onDelete(id: string): void;
  onDeleteAll(): void;
  onClose(): void;
  onPrivacy(): void;
  onSettings(): void;
  /** Present on an endpoint (signed in with a cookie). */
  onSignOut?(): void;
}

export function Sidebar(p: Props) {
  const [confirm, setConfirm] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null);
  const groups: [string, ConversationSummary[]][] = [];
  const searching = p.query.trim().length > 0;
  for (const c of p.conversations) {
    const g = searching ? "Results" : groupOf(c.updated_at);
    const last = groups[groups.length - 1];
    if (last && last[0] === g) last[1].push(c);
    else groups.push([g, [c]]);
  }
  const nextTheme: Record<ThemePref, ThemePref> = { system: "light", light: "dark", dark: "system" };
  const saveName = () => {
    if (!renaming) return;
    const title = renaming.title.trim();
    if (title) p.onRename(renaming.id, title);
    setRenaming(null);
  };
  return (
    <aside className={`sidebar${p.open ? " is-open" : ""}`} aria-label="Conversations">
      <div className="sidebar-head">
        <div className="brand">
          <Mark />
          <span className="brand-name">PGW Chat</span>
        </div>
        <button type="button" className="icon-btn" onClick={p.onClose} aria-label="Close sidebar">
          <IconSidebar className="only-wide" />
          <IconClose className="only-narrow" />
        </button>
      </div>
      <button type="button" className="new-chat" onClick={p.onNew}>
        <IconPlus />
        New chat
      </button>
      <label className="conv-search">
        <IconSearch />
        <input type="search" value={p.query} placeholder="Search chats" aria-label="Search chats" autoComplete="off"
          spellCheck={false} onChange={(e) => p.onQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape" && p.query) {
              e.stopPropagation();
              p.onQuery("");
            }
          }} />
      </label>
      <nav className="conv-list">
        {p.conversations.length === 0 ? (
          <p className="conv-empty">
            {searching ? "No chat contains that." : p.persistent ? "Your conversations will appear here." : p.preview ? "Chats are kept in memory for this browser session only." : "History is off: chats are not saved."}
          </p>
        ) : null}
        {groups.map(([g, items]) => (
          <div key={g} className="conv-group">
            <div className="conv-group-label">{g}</div>
            {items.map((c) => (
              <div key={c.id} className={`conv-item${c.id === p.current ? " is-current" : ""}${c.snippet ? " has-snippet" : ""}`}>
                {confirm === c.id ? (
                  <div className="conv-confirm">
                    <span>Delete this chat?</span>
                    <button type="button" className="link-btn danger" onClick={() => { setConfirm(null); p.onDelete(c.id); }}>
                      Delete
                    </button>
                    <button type="button" className="link-btn" onClick={() => setConfirm(null)}>
                      Keep
                    </button>
                  </div>
                ) : renaming?.id === c.id ? (
                  <input className="conv-rename" aria-label="Chat name" value={renaming.title} maxLength={80} autoFocus
                    onChange={(e) => setRenaming({ id: c.id, title: e.target.value })}
                    onBlur={saveName}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") saveName();
                      else if (e.key === "Escape") {
                        e.stopPropagation();
                        setRenaming(null);
                      }
                    }} />
                ) : (
                  <>
                    <button type="button" className="conv-title" onClick={() => p.onOpen(c.id)} title={c.title}
                      aria-current={c.id === p.current ? "page" : undefined}>
                      <span className="conv-title-text">{c.title || "New chat"}</span>
                      {c.snippet ? <span className="conv-snippet">{c.snippet}</span> : null}
                    </button>
                    <button type="button" className="icon-btn subtle conv-act" aria-label={`Rename ${c.title || "chat"}`} title="Rename"
                      onClick={() => setRenaming({ id: c.id, title: c.title || "" })}>
                      <IconEdit />
                    </button>
                    <button type="button" className="icon-btn subtle conv-act conv-del" aria-label={`Delete ${c.title || "chat"}`} title="Delete"
                      onClick={() => setConfirm(c.id)}>
                      <IconTrash />
                    </button>
                  </>
                )}
              </div>
            ))}
          </div>
        ))}
      </nav>
      {confirm === "*" ? (
        <div className="sidebar-confirm" role="alertdialog" aria-label="Clear all data">
          <p>Delete every chat and every attached document{p.persistent ? "" : " of this session"}? This cannot be undone.</p>
          <button type="button" className="link-btn danger" onClick={() => { setConfirm(null); p.onDeleteAll(); }}>
            Delete all
          </button>
          <button type="button" className="link-btn" onClick={() => setConfirm(null)}>
            Cancel
          </button>
        </div>
      ) : null}
      <div className="sidebar-foot">
        <button type="button" className="foot-btn" onClick={p.onPrivacy}>
          <IconLock />
          Privacy
        </button>
        <button type="button" className="foot-btn" onClick={p.onSettings} aria-label="Settings and connection check"
          title="Settings and connection check">
          <IconGauge />
        </button>
        <button type="button" className="foot-btn" onClick={() => p.onTheme(nextTheme[p.theme])}
          aria-label={`Theme: ${p.theme}`} title={`Theme: ${p.theme}`}>
          {p.theme === "light" ? <IconSun /> : p.theme === "dark" ? <IconMoon /> : <IconMonitor />}
        </button>
        <button type="button" className="foot-btn" onClick={() => setConfirm("*")} title="Clear all data"
          aria-label="Clear all data: delete all chats and documents">
          <IconTrash />
        </button>
        {p.onSignOut ? (
          <button type="button" className="foot-btn" onClick={p.onSignOut} title="Sign out" aria-label="Sign out">
            <IconLogout />
          </button>
        ) : null}
      </div>
    </aside>
  );
}
