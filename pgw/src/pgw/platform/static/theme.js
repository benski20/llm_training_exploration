// Apply the theme before first paint (loaded synchronously in <head>; no inline script under the CSP).
// Light is the default. "dark" is the visitor's choice; "system" follows the device setting.
(function () {
  var root = document.documentElement;
  var t = null;
  try {
    t = localStorage.getItem("pgw-theme");
  } catch (e) {
    /* storage unavailable: the default applies */
  }
  var dark = t === "dark";
  if (t === "system" && window.matchMedia) dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.setAttribute("data-theme", dark ? "dark" : "light");
  root.classList.add("js");
})();
