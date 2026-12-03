// PGW platform: the access token of a customer's endpoint, handled in the browser only.
//
// The endpoint (a server in the customer's own cloud account) is protected by one access token. This script makes
// that token when a server is launched and hands it to the endpoint's chat when the chat is opened, so that the
// user is not asked for it. The platform's servers must never receive it:
//   * the token is made here with crypto.getRandomValues (256 bits) and kept in this browser's localStorage;
//   * this file makes no network request of any kind, writes no cookie, fills no form field and never changes
//     this page's own address (tests/platform/test_chat_page.py checks the source, and a browser test checks that
//     no request to the platform ever contains the token);
//   * at launch the token is shown once for pasting into the AWS form (AWS does not take secret fields from a
//     link); AWS stores it as a secret in the customer's account;
//   * opening a chat adds the token to the chat's address as its fragment ("#token=..."). Browsers do not send
//     the fragment to any server, not in the request and not in a Referer. The chat's page signs in with it and
//     removes it from the address before it does anything else;
//   * a token is handed to one address only: the first chat address it was used with. If an endpoint of the same
//     name later shows another address, the token stays here and the chat asks for it.
(function () {
  "use strict";
  var KEY = "pgw-endpoint-tokens";
  var TOKEN = /^[A-Za-z0-9_-]{43,128}$/;
  var NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

  function valid(x) {
    return x && typeof x === "object" && typeof x.stack === "string" && NAME.test(x.stack) &&
      typeof x.token === "string" && TOKEN.test(x.token) &&
      (x.address === undefined || typeof x.address === "string");
  }

  // [{stack, token, made, address?}], oldest first
  function load() {
    try {
      var v = JSON.parse(localStorage.getItem(KEY) || "[]");
      return Array.isArray(v) ? v.filter(valid) : [];
    } catch (e) { return []; }
  }

  function save(list) {
    try {
      if (list.length) localStorage.setItem(KEY, JSON.stringify(list.slice(-16)));
      else localStorage.removeItem(KEY);
      return true;
    } catch (e) { return false; }
  }

  function make() {
    var bytes = new Uint8Array(32);
    window.crypto.getRandomValues(bytes);
    var s = "";
    for (var i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return window.btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }

  // The token of a launch that has not been opened yet (no address), newest first.
  function pending(list, stack) {
    for (var i = list.length - 1; i >= 0; i--) {
      if (list[i].stack === stack && !list[i].address) return list[i];
    }
    return null;
  }

  // ---- the quickstart: make the token for the AWS form ---------------------------------------------------------
  var box = document.getElementById("qs-token");
  if (box) {
    var stack = box.getAttribute("data-stack") || "";
    var makeBtn = document.getElementById("qs-token-make");
    var made = document.getElementById("qs-token-made");
    var value = document.getElementById("qs-token-value");
    var ask = document.getElementById("qs-token-ask");
    var problem = document.getElementById("qs-token-error");
    var usable = NAME.test(stack) && window.crypto && typeof window.crypto.getRandomValues === "function";
    var show = function (entry) {
      value.textContent = entry.token;
      made.hidden = false;
      if (ask) ask.hidden = true;
    };
    if (usable && makeBtn && made && value) {
      box.hidden = false;
      var before = pending(load(), stack);
      if (before) makeBtn.textContent = "Show access token";
      makeBtn.addEventListener("click", function () {
        var list = load();
        var entry = pending(list, stack);
        if (!entry) {
          entry = { stack: stack, token: make(), made: Date.now() };
          list.push(entry);
          if (!save(list)) {
            if (problem) problem.hidden = false;
            makeBtn.disabled = true;
            return;
          }
        }
        show(entry);
      });
    }
  }

  // ---- the Chat page: open an endpoint's chat signed in ----------------------------------------------------------
  function chatAddress(href) {
    var u;
    try { u = new URL(href); } catch (e) { return null; }
    if (u.protocol !== "https:" && u.protocol !== "http:") return null;
    if (u.username || u.password || u.search || u.hash) return null;
    if (u.origin === window.location.origin) return null;  // never to this platform
    if (!/\/chat\/$/.test(u.pathname)) return null;
    return u.href;
  }

  // The entry for an endpoint: the one bound to this address, else a launch of this name that is not bound yet.
  // "moved": a token of this name exists but belongs to another address.
  function entryFor(list, name, address) {
    var i;
    for (i = list.length - 1; i >= 0; i--) if (list[i].address === address) return { entry: list[i] };
    var p = pending(list, name);
    if (p) return { entry: p };
    for (i = list.length - 1; i >= 0; i--) if (list[i].stack === name) return { moved: true };
    return {};
  }

  var rows = document.querySelectorAll("li.chat-endpoint");
  Array.prototype.forEach.call(rows, function (row) {
    var link = row.querySelector("a[data-chat-open]");
    if (!link) return;
    var name = row.getAttribute("data-endpoint") || "";
    var plain = link.getAttribute("href") || "";
    var address = chatAddress(plain);
    var note = row.querySelector("[data-token-note]");
    var moved = row.querySelector("[data-token-moved]");
    var held = row.querySelector("[data-token-held]");
    var forget = row.querySelector("[data-token-forget]");

    function state() {
      var got = address ? entryFor(load(), name, address) : {};
      if (note) note.hidden = !!got.entry || !!got.moved;
      if (moved) moved.hidden = !got.moved;
      if (held) held.hidden = !got.entry;
      return got;
    }

    state();
    var hand = function () {
      if (!address) return;
      var list = load();
      var got = entryFor(list, name, address);
      if (!got.entry) return;
      if (!got.entry.address) {  // first use: from now on this token goes to this address only
        got.entry.address = address;
        save(list);
      }
      link.setAttribute("href", address + "#token=" + got.entry.token);
      // the link keeps the token only for this navigation
      window.setTimeout(function () { link.setAttribute("href", plain); }, 0);
    };
    link.addEventListener("click", hand);
    link.addEventListener("auxclick", hand);
    window.addEventListener("pageshow", function () { link.setAttribute("href", plain); state(); });
    if (forget) {
      forget.addEventListener("click", function () {
        save(load().filter(function (x) { return !(x.address === address || (x.stack === name && !x.address)); }));
        state();
      });
    }
  });
})();
