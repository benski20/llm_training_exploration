// PGW platform: progressive enhancements only (every page works without JavaScript).
//   * copy buttons ([data-copy="#id"]), announced to screen readers
//   * theme toggle in the top bar and the theme choice in Settings (light is the default)
//   * the papers' print button ([data-print])
//   * filter selects that submit on change ([data-autosubmit])
(function () {
  "use strict";
  var KEY = "pgw-theme";
  var root = document.documentElement;

  var live = document.createElement("div");
  live.className = "sr-only";
  live.setAttribute("aria-live", "polite");
  document.body.appendChild(live);
  function announce(msg) {
    live.textContent = "";
    window.setTimeout(function () { live.textContent = msg; }, 30);
  }

  // ---- copy ------------------------------------------------------------------------------------
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.className = "sr-only";
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      if (ok) resolve(); else reject(new Error("copy failed"));
    });
  }
  document.querySelectorAll("[data-copy]").forEach(function (btn) {
    btn.hidden = false;
    btn.addEventListener("click", function () {
      var el = document.querySelector(btn.getAttribute("data-copy"));
      if (!el) return;
      var text = "value" in el && el.value !== undefined ? el.value : el.textContent;
      var label = btn.querySelector(".copy-label");
      var before = label ? label.textContent : null;
      copyText(text || "").then(function () {
        btn.classList.add("is-copied");
        if (label) label.textContent = "Copied";
        announce("Copied to clipboard");
        window.setTimeout(function () {
          btn.classList.remove("is-copied");
          if (label) label.textContent = before;
        }, 1600);
      }, function () {
        var range = document.createRange();
        range.selectNodeContents(el);
        var sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        announce("Press Control C or Command C to copy");
      });
    });
  });

  // ---- theme -----------------------------------------------------------------------------------
  // Light unless the visitor chose "dark" or "system" (kept in this browser only).
  var media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var choice = "light";
  try {
    var saved = localStorage.getItem(KEY);
    if (saved === "dark" || saved === "system") choice = saved;
  } catch (e) { /* storage unavailable: light, and a choice lasts for this page */ }
  function effective() {
    if (choice === "system") return media && media.matches ? "dark" : "light";
    return choice;
  }
  function apply() {
    root.setAttribute("data-theme", effective());
    document.querySelectorAll("[data-theme-choice]").forEach(function (r) { r.checked = r.value === choice; });
    document.querySelectorAll(".theme-toggle").forEach(function (b) {
      b.setAttribute("aria-label", effective() === "dark" ? "Switch to light theme" : "Switch to dark theme");
    });
  }
  function setTheme(next) {
    choice = next;
    try {
      if (next === "light") localStorage.removeItem(KEY); else localStorage.setItem(KEY, next);
    } catch (e) { /* this page only */ }
    apply();
  }
  document.querySelectorAll(".theme-toggle").forEach(function (b) {
    b.hidden = false;
    b.addEventListener("click", function () { setTheme(effective() === "dark" ? "light" : "dark"); });
  });
  document.querySelectorAll("[data-theme-choice]").forEach(function (r) {
    r.addEventListener("change", function () { if (r.checked) setTheme(r.value); });
  });
  if (media && media.addEventListener) media.addEventListener("change", apply);
  apply();

  // ---- print (the papers) ------------------------------------------------------------------------
  document.querySelectorAll("[data-print]").forEach(function (b) {
    b.hidden = false;
    b.addEventListener("click", function () { window.print(); });
  });

  // ---- sign-up link ----------------------------------------------------------------------------
  // The code travels in the URL fragment (/signup#pgws-...), which the browser never sends to a server or puts in a
  // Referer. Move it into the form and remove it from the address bar and history.
  var signupCode = document.getElementById("signup-code");
  if (signupCode) {
    var frag = window.location.hash ? window.location.hash.slice(1) : "";  // URL-safe characters only
    if (frag) {
      signupCode.value = frag;
      try { window.history.replaceState(null, "", window.location.pathname + window.location.search); } catch (e) { /* keep */ }
    }
    if (!signupCode.value) {
      var missing = document.getElementById("signup-missing");
      var signupForm = document.getElementById("signup-form");
      if (missing) missing.hidden = false;
      if (signupForm) signupForm.hidden = true;
    }
  }

  // ---- filters ---------------------------------------------------------------------------------
  document.querySelectorAll("select[data-autosubmit]").forEach(function (s) {
    s.addEventListener("change", function () { if (s.form) s.form.submit(); });
  });
})();
