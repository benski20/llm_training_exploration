// PGW platform, Chat page: the fallback door to a chat whose endpoint is not listed.
//
// The chat is served by the customer's endpoint server, not by this platform. This script only remembers an
// address the user typed and points the "Open chat" link at it:
//   * the address is kept in this browser's localStorage and nowhere else;
//   * this file makes no network request of any kind and never changes this page's own address, so the address
//     cannot reach the platform (tests/platform/test_chat_page.py checks both, in the source and in a browser);
//   * the link opens the chat in this tab with rel="noreferrer": no Referer for the chat;
//   * nothing is embedded: an iframe would put the provider's page around the customer's plaintext.
// The listed endpoints and their access tokens are endpoint-token.js.
(function () {
  "use strict";
  var KEY = "pgw-chat-address";
  var input = document.getElementById("chat-address");
  var go = document.getElementById("chat-go");
  var error = document.getElementById("chat-address-error");
  var remembered = document.getElementById("chat-remembered");
  var forget = document.getElementById("chat-forget");
  if (!input || !go) return;

  function stored() {
    try { return localStorage.getItem(KEY) || ""; } catch (e) { return ""; }
  }

  // The address as the chat's own: https://host[:port]/chat/. A pasted EndpointUrl (".../v1") or a bare host is
  // completed; anything that is not an http(s) address, or that is this console itself, is refused.
  function normalise(raw) {
    var text = (raw || "").trim();
    if (!text) return { url: "", problem: "" };
    var web = "The address must be a web address, starting with https.";
    if (/^(javascript|data|file|blob|about|vbscript):/i.test(text)) return { url: "", problem: web };
    if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(text)) text = "https://" + text;
    var u;
    try { u = new URL(text); } catch (e) { return { url: "", problem: "That is not an address." }; }
    if (u.protocol !== "https:" && u.protocol !== "http:") return { url: "", problem: web };
    if (u.username || u.password) return { url: "", problem: "Leave out the user name and password." };
    if (u.origin === window.location.origin) return { url: "", problem: "That is this console. Enter the address of your own server." };
    var path = u.pathname.replace(/\/+$/, "");
    if (path === "" || path === "/v1") path = "/chat";
    u.pathname = path + "/";
    u.search = "";
    u.hash = "";
    return { url: u.href, problem: "", plain: u.protocol === "http:" };
  }

  function show(problem) {
    if (!error) return;
    error.textContent = problem;
    error.hidden = !problem;
    if (problem) input.setAttribute("aria-invalid", "true"); else input.removeAttribute("aria-invalid");
  }

  function sync(quiet) {
    var got = normalise(input.value);
    if (got.url) {
      go.setAttribute("href", got.url);
      go.setAttribute("aria-disabled", "false");
    } else {
      go.removeAttribute("href");
      go.setAttribute("aria-disabled", "true");
    }
    show(quiet ? "" : got.problem);
    if (remembered) remembered.hidden = !(got.url && got.url === stored());
    return got;
  }

  input.value = stored();
  sync(true);
  input.addEventListener("input", function () { sync(true); });
  input.addEventListener("change", function () { sync(false); });
  input.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter") {
      ev.preventDefault();
      if (sync(false).url) go.click();
    }
  });
  go.addEventListener("click", function (ev) {
    var got = sync(false);
    if (!got.url) { ev.preventDefault(); return; }
    input.value = got.url;
    try { localStorage.setItem(KEY, got.url); } catch (e) { /* this visit only */ }
    if (remembered) remembered.hidden = false;
  });
  if (forget) {
    forget.addEventListener("click", function () {
      try { localStorage.removeItem(KEY); } catch (e) { /* nothing stored */ }
      input.value = "";
      sync(true);
      input.focus();
    });
  }
})();
