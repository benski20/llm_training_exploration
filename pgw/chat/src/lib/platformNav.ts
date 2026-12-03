// The PGW platform's navigation, as the platform's own pages show it (src/pgw/platform/ui.py NAV_GROUPS; a test
// compares the two). An endpoint that knows the platform's address shows it beside the chat as plain links, so that
// the chat reads as the platform's Chat section while it is served by the customer's own server. Nothing is loaded
// from the platform: these are links, the icons are drawn here.

export interface PlatformNavItem {
  key: string;
  label: string;
  path: string;
}

export const PLATFORM_NAV: { group: string; items: PlatformNavItem[] }[] = [
  {
    group: "Build",
    items: [
      { key: "overview", label: "Overview", path: "/" },
      { key: "quickstart", label: "Quickstart", path: "/quickstart" },
      { key: "keys", label: "API keys", path: "/keys" },
      { key: "models", label: "Models", path: "/models" },
      { key: "chat", label: "Chat", path: "/chat" },
    ],
  },
  {
    group: "Observe",
    items: [
      { key: "usage", label: "Usage", path: "/usage" },
      { key: "requests", label: "Requests", path: "/requests" },
    ],
  },
  { group: "Learn", items: [{ key: "resources", label: "Resources", path: "/resources" }] },
  { group: "Organisation", items: [{ key: "settings", label: "Settings", path: "/settings" }] },
];

/** The platform's address as the server gave it, if it is one a link may carry (http or https, nothing else). */
export function platformBase(raw: string | undefined | null): string | null {
  if (!raw) return null;
  let u: URL;
  try {
    u = new URL(raw);
  } catch {
    return null;
  }
  if ((u.protocol !== "https:" && u.protocol !== "http:") || u.username || u.password || u.search || u.hash) return null;
  return u.origin + u.pathname.replace(/\/+$/, "");
}
