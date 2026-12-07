# PGW Console: API contract (v1)

The console is a static single-page app served by the gateway at `/console/` (built from
`pgw/console/`, output committed to `src/pgw/console/static/`). It talks only to the gateway it is
served from. No external network resources: no CDNs, web fonts or analytics.

## Authentication

| method | path | body / response |
|---|---|---|
| POST | `/console/api/login` | `{"token": "<admin or viewer token>"}` -> `200 {"role", "csrf"}` (role is `admin` or `viewer`), sets cookie `pgw_console` (HttpOnly, SameSite=Strict, Secure unless plain-HTTP loopback, Path=/, 8 h idle expiry) |
| POST | `/console/api/logout` | -> `204`, clears the session |
| GET | `/console/api/me` | -> `200 {"role", "csrf", "expires_at", "version", "auth", "user"}` or `401`; `auth` is `"token"` or `"oidc"`, `user` is `{"sub", "email", "name"}` for single sign-on (`email`/`name` may be `null`) and `null` for token sign-in |
| GET | `/console/api/auth-methods` | -> `200 {"token": bool, "oidc": {"enabled": bool, "label": str}}` (no session needed): which sign-in options the sign-in page shows |
| GET | `/console/api/oidc/login` | single sign-on start: `302` to the identity provider (see below); `404` when SSO is not configured |
| GET | `/console/api/oidc/callback` | redirect URI registered at the provider: on success sets the same `pgw_console` cookie as token login and answers `302 Location: /console/`; on failure an HTML page with status `400`, `401`, `403`, `429` or `503` |

- The console is served when `PGW_GATEWAY_CONSOLE_ENABLED` is true (the default). When false, nothing
  under `/console/` exists and session cookies are ignored; the `/admin/*` data endpoints below still
  work with the Bearer admin token.
- Sessions live in gateway memory (lost on restart, not shared between replicas): 8 h idle expiry,
  24 h absolute expiry, at most 1000 at once (least recently used dropped). The session id is a random
  256-bit value; the gateway stores only its SHA-256. `expires_at` is Unix seconds (the earlier of
  idle and absolute expiry; every authenticated request refreshes the idle timer). The cookie carries
  `Max-Age` of the absolute lifetime. `version` is the gateway package version (`pgw.__version__`).
- `Secure` is omitted only when the request is plain HTTP, the `Host` is a loopback name or address
  and the client address is loopback (local development). Behind a TLS-terminating proxy, run the
  gateway with the proxy's forwarded scheme (uvicorn `--proxy-headers`) or keep the default
  (non-loopback `Host`), so the cookie stays `Secure`.
- Login body must be JSON. Attempts are limited to 10 per minute per client address (all attempts
  count; `429` with `Retry-After` above that). Audit events: `console.login` (`reason` = role),
  `console.login_failed`, `console.logout`; the actor id is `console-<role>:<8 hex>` (a random
  per-session id, never token or cookie material). Admin actions made through the console carry that
  actor id in `key_id`.
- If no admin token is configured, `POST /console/api/login` answers `503` (`unavailable`, "console
  login is disabled") even when viewer tokens exist; so does `GET /console/api/me` unless single
  sign-on is configured.
- `POST /console/api/logout` needs `X-PGW-CSRF` when a live session cookie is sent (viewers may sign
  out); without a live session it answers `204` anyway and clears the cookie.
- Cookie-authenticated errors: `401` no or expired session, `403` (`permission_denied`) for a missing
  or wrong CSRF token or a viewer write.

- `token` in `/console/api/auth-methods` is true when token sign-in is enabled
  (`PGW_GATEWAY_CONSOLE_TOKEN_LOGIN_ENABLED`, default true) and an admin token is configured. With
  `PGW_GATEWAY_CONSOLE_TOKEN_LOGIN_ENABLED=false` (allowed only when SSO is configured)
  `POST /console/api/login` answers `403` (`permission_denied`); the admin token still works as a
  Bearer token on `/admin/*`. `oidc.label` is `PGW_GATEWAY_CONSOLE_OIDC_LABEL` (default `SSO`); the
  page shows "Sign in with <label>".
- Admin tokens: the gateway's existing `PGW_GATEWAY_ADMIN_TOKEN`. Viewer tokens: optional
  `PGW_GATEWAY_CONSOLE_VIEWER_TOKENS_FILE` (one token per line; SHA-256 stored in memory only).
- Every console request that changes state (POST, PUT, DELETE) must send header `X-PGW-CSRF: <csrf>`.
- The admin endpoints below accept either `Authorization: Bearer <admin token>` (unchanged, for scripts)
  or a console session cookie, plus the CSRF header for writes. Viewers may only use GET.
- Login attempts are rate limited (per client IP) and audited; failures return `401 {"error": {...}}`.

### Single sign-on (OpenID Connect)

Optional; off unless `PGW_GATEWAY_CONSOLE_OIDC_ISSUER` and `PGW_GATEWAY_CONSOLE_OIDC_CLIENT_ID` are
set. Configuration and provider examples: [console-sso.md](../operations/console-sso.md).

- The gateway is a confidential client using the authorization code flow with PKCE (`S256`),
  `state` and `nonce`. `GET /console/api/oidc/login` creates a pending sign-in (random `state`,
  `nonce` and `code_verifier`, kept in gateway memory for 10 minutes, at most 1000 at once, single
  use) and sets cookie `pgw_oidc` (HttpOnly, SameSite=Lax, Path=/console/api/oidc/, 10 min) that binds
  it to the browser. It then redirects to the provider's `authorization_endpoint` with
  `response_type=code`, `client_id`, `redirect_uri` (`PGW_GATEWAY_CONSOLE_OIDC_REDIRECT_URL`),
  `scope`, `state`, `nonce`, `code_challenge` and `code_challenge_method=S256`. Sign-in starts are
  limited to 30 per minute per client address.
- `GET /console/api/oidc/callback` (query `code`, `state`, optional `iss`, or `error`) counts against
  the login rate limit (10 per minute per client address, shared with `POST /console/api/login`),
  consumes the pending sign-in (an unknown, expired, reused or other-browser `state` is `400`), checks
  `iss` against the issuer when the provider sends it (RFC 9207), and redeems the code at the
  `token_endpoint` with `code_verifier` and the client secret (HTTP Basic; form fields only when the
  provider supports only `client_secret_post`). Provider errors and refused exchanges are `401`; an
  unreachable provider is `503`.
- ID token checks: compact JWS signed with `RS256` (RSA of at least 2048 bits) or `ES256` (P-256)
  only (`none`, `HS*` and every other `alg` are refused, as are `jku`, `jwk`, `x5u` and `crit`
  headers); key from the provider's JWKS by `kid` (cached for an hour; an unknown `kid` refetches the
  JWKS, at most every 30 s); `iss` equals the issuer exactly; `aud` contains the client id; `azp`
  equals the client id when present and is required with several audiences; `exp`, `iat` and `nbf`
  with 60 s leeway, and `iat` at most 10 minutes old; `nonce` equals the pending sign-in's; `sub`
  present. Failures are `401`.
- Role: the claim `PGW_GATEWAY_CONSOLE_OIDC_ROLE_CLAIM` (default `groups`; a dotted path such as
  `realm_access.roles` reads a nested claim; a string or a list of strings) is matched against
  `PGW_GATEWAY_CONSOLE_OIDC_ADMIN_VALUES` first, then `PGW_GATEWAY_CONSOLE_OIDC_VIEWER_VALUES`.
  Neither matches: `403`. With `PGW_GATEWAY_CONSOLE_OIDC_ALLOWED_DOMAINS` set, the `email` claim's
  domain must be in the list (exact match, case-insensitive) and `email_verified` must not be
  `false`, else `403`.
- Success creates the same session as token login (cookie, CSRF token, expiry, role rules) with
  `auth: "oidc"` and `user` from the `sub`, `email` and `name` (or `preferred_username`) claims. No
  provider token (code, access token, ID token) is stored or logged. Audit: `console.login` with
  `method: "oidc"`, `subject` (the `sub` claim), `email` and `reason` = role;
  `console.login_failed` with `method: "oidc"`, `code` and `reason` (`oidc_bad_state`,
  `oidc_bad_binding`, `oidc_provider_error`, `oidc_token_error`, `oidc_bad_token`, `oidc_bad_alg`,
  `oidc_unknown_key`, `oidc_bad_signature`, `oidc_bad_issuer`, `oidc_bad_audience`, `oidc_expired`,
  `oidc_bad_nonce`, `oidc_bad_claims`, `oidc_no_role`, `oidc_domain_not_allowed`,
  `oidc_unreachable`, `oidc_bad_response`, `oidc_bad_discovery`), plus `subject` and `email` for the
  `403` cases. Token logins carry `method: "token"`.
- Signing out (`POST /console/api/logout`) ends the console session only, not the session at the
  identity provider.

## Data endpoints (all JSON)

| method | path | role | notes |
|---|---|---|---|
| GET | `/admin/status` | viewer | existing: models, backend counters, sessions, breaker, client, noise monitor; per model also `speculation` and `prefix_cache` (below) |
| GET | `/admin/masks` | viewer | existing: mask inventory per model |
| GET | `/admin/keys` | viewer | existing: API keys (never the secret) |
| POST | `/admin/keys` | admin | existing: create; the secret is shown once |
| DELETE | `/admin/keys/{key_id}` | admin | existing: revoke |
| POST | `/admin/models/{name}/reload` | admin | existing |
| POST | `/admin/models/{name}/reset` | admin | existing |
| GET | `/admin/overview` | viewer | NEW: `{"version", "uptime_s", "models": [{"name", "state", "ring", "ready", "reason", "masks_available", "masks_runway_s"}], "requests_24h", "tokens_24h", "errors_24h", "integrity_failures_total", "freivalds_checked_total", "stream_requests_total", "privacy": {"masked": true, "ring", "freivalds_rate", "noise_monitor": {...}}}` |
| GET | `/admin/usage?window=24h` (1h, 24h or 7d) | viewer | NEW: `{"window", "bucket_s", "series": [{"t": <unix s>, "requests", "prompt_tokens", "completion_tokens", "errors", "p50_ms", "p95_ms", "ttft_p50_ms", "masks_consumed"}], "by_model": {...}, "by_key": {...}}` from the audit log |
| GET | `/admin/audit?limit=100&before=<ts>&key_id=&model=&status=` | viewer | NEW: newest-first audit events (the JSONL records; never prompts or completions) `{"events": [...], "next_before": <ts or null>}` |
| POST | `/console/api/playground/chat` | admin | NEW: same body as `/v1/chat/completions` (incl. `stream`); runs as the built-in key `console-playground` so usage is attributed and quota-limited; SSE when streaming |

Errors use the gateway's existing shape `{"error": {"message", "type", "code", "param"}}`.

### Computed fields (what the numbers mean)

- `/admin/status` (2026-11-27): each model has `speculation` = `{"mode"}` with `mode` `"off"`, or
  `{"mode", "tokens", "strict", "rows"}` with `mode` `"lookup"` (prompt lookup), `"draft_head"` or
  `"draft_model"`, `tokens` the drafts per pass (`spec_tokens`), `strict` true when every pass sends a fixed
  row count (`spec_rows`, else `null`); and `prefix_cache` = `{"mode"}` with `mode` `"off"` or
  `"conversation"` (opt-in, `prefix_cache`), plus, when on, the cache's counters and sizes: `hits`, `misses`,
  `mismatches`, `reused_tokens`, `stored`, `evicted`, `expired`, `refused`, `waits`, `wiped_all`, `entries`,
  `bytes`, `max_bytes`, `ttl_s`, `settling`. Both are public configuration and counts: never cache keys,
  tokens or content. Not in the API (the console shows nothing for them): the mask scheme (`pks-v3` or
  `mlwe` is a mask factory setting the gateway does not see) and the client library's mask-generation
  phases (`maskgen_stalled`, `ProviderStalledError`: they live in the client library's in-process factory,
  which runs without the console; `pgw sdk status` shows them).

- `/admin/overview`: `requests_24h`, `tokens_24h` (prompt + completion) and `errors_24h` come from the
  same audit-log aggregation as `/admin/usage?window=24h` (`inference` events). An error is an
  `inference` event with `status >= 400` (including 4xx such as rate limits). `masks_runway_s` is
  `masks_available / (masks consumed by that model in the last 24 h / 86400)`, `null` when nothing was
  consumed or the model is not masked (`masks_available` is `null` for dev-mode models).
  `integrity_failures_total` and `freivalds_checked_total` are the masked backends' counters since the
  model last started (process-local; the Prometheus counter `pgw_gateway_integrity_failures_total` is
  the durable alerting signal). `stream_requests_total` counts streaming API requests since gateway
  start-up. `privacy.masked` is true when every model runs in `masked` mode; `privacy.ring` is the
  masked models' ring (comma-separated if they differ); `privacy.freivalds_rate` is the lowest rate of
  the masked models; `privacy.noise_monitor` is `{"enabled", "fail_closed", "alarm", "models": {name:
  {...status}}}`. Each model entry also has `mode`; the response also has `production_policy`.
- `/admin/usage`: buckets are 60 s (`1h`), 900 s (`24h`) and 3600 s (`7d`); `t` is the bucket start
  (aligned to the bucket size), every bucket of the window is present (empty ones have zero counts and
  `null` percentiles). `p50_ms`/`p95_ms` are nearest-rank percentiles of the request `duration_ms`
  (for streams: until the stream closed), `ttft_p50_ms` of `ttft_ms`. `by_model` and `by_key` map a
  model name / `key_id` to the same fields without `t` (`by_key` entries add `name`, the key's name
  when known). Extra fields: `totals` (the whole window), `source` (`"audit_log"`, or `null` when no
  `PGW_GATEWAY_AUDIT_LOG_FILE` is configured: then all counts are zero) and `truncated` (the read
  bound of 128 MiB from the end of the file was hit, so older events in the window are missing).
  Only the current audit file is read (not rotated ones). Results are cached for 5 s.
- `/admin/audit`: `limit` is 1-1000 (default 100). `before` is exclusive and takes an audit `ts`
  string (as returned in `next_before`) or Unix seconds. Filters (exact match): `key_id`, `model`,
  `event` (e.g. `inference`, `admin.key_created`, `console.login`) and `status` (`200`, `2xx`, `4xx`,
  `5xx`, `ok` = below 400, `error` = 400 and above). Events sharing the timestamp of the last returned
  event are all included, so a page can exceed `limit` slightly but paging never skips events. Each
  event has only `ts`, `event` and the audit allowlist fields (`pgw.gateway.audit.AUDIT_FIELDS`).
  Extra field `truncated`: one call reads at most 128 MiB; if that bound was hit, `next_before`
  continues below the oldest line examined (the page may then hold fewer than `limit` events).
- `/console/api/playground/chat` accepts the admin session (with `X-PGW-CSRF`) or the Bearer admin
  token; viewers and API keys get `403`. It runs as `console-playground` with the gateway default
  limits (`PGW_GATEWAY_REQUESTS_PER_MINUTE`, `PGW_GATEWAY_TOKENS_PER_MINUTE`,
  `PGW_GATEWAY_DAILY_TOKEN_QUOTA`) and at most 4 concurrent requests; its audit records have
  `key_id: "console-playground"` and `endpoint: "chat"`.

## Security headers on `/console/*`

`Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:;
connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'`, `X-Frame-Options: DENY`,
`Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store` on API
responses, long-lived immutable caching for hashed assets.

`Cache-Control: no-store` is also set on `/admin/*` responses. Static files: `/console/assets/*` get
`public, max-age=31536000, immutable` (so asset file names must contain a content hash),
`index.html` and other top-level files `no-cache`. `GET /console` redirects (`308`) to `/console/`.
A path under `/console/` that is not a file falls back to `index.html` (client-side routes) unless it
is under `assets/` or its last segment contains a dot (then `404`); unknown `/console/api/*` paths
are JSON `404`s. Paths with `..`, hidden (dot) segments or backslashes never resolve outside the
static directory. If the console has not been built (`src/pgw/console/static/index.html` missing),
`/console/` and client routes answer `200` with a short page saying so.

## The web listener: the address browsers use

A provider that verifies client certificates (`PGW_SERVICE_TLS__CA_FILE`: SDK installations get a certificate when
they enrol) sends a certificate request in every TLS handshake on its main port, before it knows who is calling. A
browser answers a certificate request by searching the user's certificate stores, and Chrome on macOS then shows a
system dialog asking for an administrator's password ("wants to use the System keychain"). So the developer platform
has its own listener:

| Setting | Default | Meaning |
|---|---|---|
| `PGW_SERVICE_WEB_LISTENER` | unset | unset: on when the platform is mounted (`PGW_PLATFORM_ENABLED=1`) and a client CA is configured; nothing changes otherwise. `true`: on whenever the platform is mounted and TLS is on. `false`: off |
| `PGW_SERVICE_WEB_PORT` | `8442` | its port. Same server certificate, key, TLS versions and ciphers as the main port; no client CA, so no certificate request is ever sent |
| `PGW_SERVICE_WEB_HOST` | the service's host | its bind address |
| `PGW_SERVICE_WEB_PUBLIC_URL` | the public URL with the web port | the address browsers reach it at (`https://platform.example.com`), written into sign-up links |

* It serves the platform's mount path only. Every other path (SDK, compute, enrolment, provisioning, admin API,
  `/metrics`, `/readyz`, the stream channel) is answered `421` there (`GET /` redirects to the platform,
  `GET /healthz` answers `ok` for a load balancer). A request on it never carries a client identity: no certificate
  is asked for, and the trusted client-certificate headers are dropped.
* Sessions, cookies, the same-origin and CSRF rules, security headers and rate limits are the platform's own and
  identical on both listeners.
* SDK keys and enrolment codes keep the API address (`PGW_SERVICE_PUBLIC_URL`). The platform still answers on the
  main port (links from before the web listener keep working, with the browser prompt), but nothing we generate
  points there.
* Open the web port to the people who use the platform. With single sign-on, register the redirect address on the
  web listener (the platform's OIDC redirect URL: `https://<web address>/platform/sso/callback`).
* If the port cannot be bound the service does not start. Two providers on one host need different web ports.
* Behind a TLS-terminating proxy (`trusted_client_cert_header`, no TLS on the service) there is no web listener: give
  the platform a server block in the proxy that does not ask for client certificates.
* The browser client channel (`PGW_BROWSER_CLIENT=1`, off by default) is served on the web listener too, under
  `/c/`, and starts the listener also without the platform and without TLS on the service
  ([browser-client.md](../operations/browser-client.md)). Nothing else changes: the platform's paths and the
  `421` for every other path are what they are without it.
* Not built yet: choosing by server name on one port (the platform's own DNS name on 443, selected in the TLS
  handshake). Until then a deployment that wants the platform on 443 sets `PGW_SERVICE_WEB_PORT=443`.

## Developer platform sign-up links (`/platform/signup`)

The developer platform (`/platform`, `PGW_PLATFORM_ENABLED=1` on the provider service) can onboard a client with
one link instead of an access token issued by hand.

Operator (on the accounts database, like the other `pgw service` account commands):

```bash
pgw service signup-link create [--max-uses 1] [--expires-in 7d] [--org-quota TOKENS_PER_DAY] [--models a,b]
# -> https://provider.example.com:8442/platform/signup#pgws-...   (printed once; send it to the client)
pgw service signup-link list                # link_id, state (active|used|expired|revoked), uses/max_uses, expiry
pgw service signup-link revoke sl_...       # withdraw it; organisations it already created are not affected
```

The address in the link is the one browsers use, from `--web-url` (`--service-url` is its older name), else
`PGW_SERVICE_WEB_PUBLIC_URL`, else the service's web listener (`PGW_SERVICE_PUBLIC_URL` with `PGW_SERVICE_WEB_PORT`,
when the command runs in the service's environment and that service runs one), else `PGW_SERVICE_PUBLIC_URL` (https,
or plain http to loopback only); the mount path from `--platform-path` or `PGW_PLATFORM_PATH_PREFIX` (default `/platform`). `--expires-in` is at
most 90 days, `--max-uses` 1 to 1000. Only the SHA-256 of the code is stored; it is looked up by hash and compared
in constant time, as admin tokens are.

| method | path | body / response |
|---|---|---|
| GET | `/platform/signup` | the sign-up page (no session needed). Any query string is answered with `303` to the bare path: the code is never read from, or echoed into, a query string |
| POST | `/platform/signup` | form `code`, `org_name` (1 to 64 printable characters) -> `303 Location: /platform/keys?welcome=1` with a new `pgw_platform` session cookie; errors re-render the page: `400` (bad name or form), `403` (refused code, or a cross-origin post), `404` (the accounts service has no sign-up links), `429` (rate limit), `503` (accounts service unavailable) |
| POST | `/pgw/v1/admin/signup` | admin API, **global** admin token only (a platform running as a separate process): `{"code", "org_name", "client"?}` -> `{"org_id", "org_name", "token", "token_id", "link_id"}`; a refused code is `401` with the visitor-facing message; an organisation token is `403` |

- **The code travels in the URL fragment** (`#pgws-...`). Browsers do not send fragments to servers or put them
  in `Referer`, so the code never reaches a request line, a proxy or an access log. The page's script
  (`platform.js`, CSP `script-src 'self'`) copies it into a hidden form field and removes it from the address bar
  and history (`history.replaceState`). Without JavaScript the page says that the link needs it.
- **One use = one organisation and one access token**, in a single database transaction with the use count:
  the organisation (id derived from the name plus 6 random hex digits; its daily token quota and model scope
  from `--org-quota` / `--models`) and an admin token named `console` scoped to it: exactly what
  `pgw service admin-token create --name console --org ORG --create-org` makes, nothing more. With `--models`,
  every key of the organisation is limited to those models (a key created for "all models" gets them; a wider
  scope is refused). Concurrent requests cannot use a code more than `max_uses` times.
- **After sign-up** the visitor is signed in (same session rules as token sign-in) and lands on the Keys page,
  which shows the access token **once** ("Save this access token now") with the first steps: create an API key,
  follow the quickstart. The token is held in the platform's memory for at most 10 minutes until that page is
  shown, then dropped; later sign-ins use the token on `/platform/login`.
- **Refusals** say why, to whoever holds the code: not valid, already used, expired, or withdrawn. Audit events:
  `signup_link.created`, `signup_link.used` (with `org.created` and `admin_token.created`, actor
  `signup:<link_id>`), `signup_link.refused` (`reason`), `signup_link.revoked`. Neither the code nor the token is
  ever logged or audited.
- **Limits and origin rules:** refused codes (and malformed posts) count 10 per minute per client address (the
  sign-in limiter's rules, global cap included); every sign-up post counts toward 20 per 10 minutes per address.
  Posts must be same-origin (`Sec-Fetch-Site`, else `Origin`), like `/platform/login`; there is no session (and so
  no CSRF token) before sign-up, and the session cookie is `SameSite=Strict`.
