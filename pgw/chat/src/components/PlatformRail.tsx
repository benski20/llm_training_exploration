import type { ReactNode } from "react";
import { PLATFORM_NAV } from "../lib/platformNav";

// The platform's icons (src/pgw/platform/ui.py ICONS), drawn here: nothing is loaded from the platform.
const ICONS: Record<string, ReactNode> = {
  overview: (
    <>
      <rect x="2" y="2" width="5" height="5" rx="1" />
      <rect x="9" y="2" width="5" height="5" rx="1" />
      <rect x="2" y="9" width="5" height="5" rx="1" />
      <rect x="9" y="9" width="5" height="5" rx="1" />
    </>
  ),
  quickstart: (
    <>
      <rect x="1.8" y="2.8" width="12.4" height="10.4" rx="1.6" />
      <path d="m4.6 6.2 2 1.8-2 1.8M8.4 10h3" />
    </>
  ),
  keys: (
    <>
      <circle cx="5.5" cy="10.5" r="3" />
      <path d="M7.7 8.3 13.5 2.5M11.5 4.5l1.5 1.5M10 6l1.2 1.2" />
    </>
  ),
  models: (
    <>
      <path d="M8 1.8 13.5 5v6L8 14.2 2.5 11V5z" />
      <path d="M2.5 5 8 8.2 13.5 5M8 8.2v6" />
    </>
  ),
  chat: <path d="M2.5 4a1.5 1.5 0 0 1 1.5-1.5h8A1.5 1.5 0 0 1 13.5 4v5.5A1.5 1.5 0 0 1 12 11H7.2l-3 2.6V11H4a1.5 1.5 0 0 1-1.5-1.5z" />,
  usage: (
    <>
      <path d="M2.5 13.5h11" />
      <path d="M4.5 11V8M8 11V4.5M11.5 11V6.5" />
    </>
  ),
  requests: (
    <>
      <path d="M5.5 4h8M5.5 8h8M5.5 12h8" />
      <circle cx="2.6" cy="4" r=".6" fill="currentColor" />
      <circle cx="2.6" cy="8" r=".6" fill="currentColor" />
      <circle cx="2.6" cy="12" r=".6" fill="currentColor" />
    </>
  ),
  resources: <path d="M2.5 3.2c2-.8 3.8-.7 5.5.6v9.4c-1.7-1.3-3.5-1.4-5.5-.6zM13.5 3.2c-2-.8-3.8-.7-5.5.6v9.4c1.7-1.3 3.5-1.4 5.5-.6z" />,
  settings: (
    <>
      <circle cx="8" cy="8" r="2" />
      <path d="M8 1.8v1.6M8 12.6v1.6M1.8 8h1.6M12.6 8h1.6M3.6 3.6l1.1 1.1M11.3 11.3l1.1 1.1M3.6 12.4l1.1-1.1M11.3 4.7l1.1-1.1" />
    </>
  ),
};

function NavIcon({ name }: { name: string }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      {ICONS[name]}
    </svg>
  );
}

/** The platform's sidebar beside the chat: its mark, its sections as links to the platform, Chat as the current one.
 * `base` is the platform's address (no trailing slash). The links leave this server; they carry no Referer (the
 * page's policy) and nothing of the chat. */
export function PlatformRail({ base }: { base: string }) {
  return (
    <aside className="platform-rail" aria-label="PGW platform" data-testid="platform-rail">
      <a className="platform-brand" href={`${base}/`} rel="noreferrer">
        <svg className="platform-logo" width="24" height="24" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
          <rect width="32" height="32" rx="6" className="platform-logo-bg" />
          <path d="M11 23.5V9h6.1a4.55 4.55 0 0 1 0 9.1H11" fill="none" className="platform-logo-fg" strokeWidth="2.4"
            strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="22" cy="22.3" r="1.9" className="platform-logo-dot" />
        </svg>
        <span className="platform-brand-name">
          PGW <span className="platform-brand-sub">Platform</span>
        </span>
      </a>
      <nav className="platform-nav" aria-label="Platform">
        {PLATFORM_NAV.map((g) => (
          <div className="platform-group" key={g.group}>
            <div className="platform-group-label">{g.group}</div>
            <ul>
              {g.items.map((it) => (
                <li key={it.key}>
                  <a className={`platform-link${it.key === "chat" ? " is-active" : ""}`} href={`${base}${it.path}`}
                    rel="noreferrer" title={it.label} aria-current={it.key === "chat" ? "page" : undefined}>
                    <span className="platform-icon">
                      <NavIcon name={it.key} />
                    </span>
                    <span className="platform-label">{it.label}</span>
                  </a>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </nav>
      <div className="platform-foot">
        <p className="platform-here" data-testid="platform-here">
          This page is served by your own server, <strong>{window.location.host}</strong>. The links above go to the
          PGW platform.
        </p>
      </div>
    </aside>
  );
}
