// Blaze ASR v1.1 — Injected Floating Status Pill & Non-Focus-Stealing Plain-Text Inserter
// Idempotent: safe to inject multiple times into the same tab.

(() => {
  if (window.__blazeAsrPillLoaded) return;
  window.__blazeAsrPillLoaded = true;

  let pillEl = null;
  let pillInnerEl = null;
  let dotEl = null;
  let textEl = null;
  let meterWrapEl = null;
  let meterEl = null;
  let stopHintEl = null;
  let actionsEl = null;
  let hideTimer = null;
  let offlineMode = false;

  function ensurePill() {
    if (pillEl && document.documentElement.contains(pillEl)) return pillEl;

    const host = document.createElement("div");
    host.id = "blaze-asr-floating-pill-host";
    host.style.cssText =
      "position:fixed;right:20px;bottom:20px;z-index:2147483647;pointer-events:none;font-family:'Segoe UI',system-ui,-apple-system,sans-serif;";

    const shadow = host.attachShadow({ mode: "closed" });
    shadow.innerHTML = `
      <style>
        .pill {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 8px 13px;
          border-radius: 999px;
          background: rgba(13, 17, 23, 0.94);
          color: #e6edf3;
          border: 1.5px solid #00d4aa;
          box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
          font-size: 12.5px;
          font-weight: 600;
          line-height: 1;
          pointer-events: auto;
          user-select: none;
          cursor: pointer;
          transition: opacity 0.16s ease, transform 0.16s ease, border-color 0.16s ease;
        }
        .pill:hover {
          transform: translateY(-1px);
        }
        .pill.error {
          border-color: #f85149;
        }
        .pill.warn {
          border-color: #d29922;
          cursor: default;
        }
        .dot {
          width: 9px;
          height: 9px;
          border-radius: 50%;
          background: #f85149;
          flex-shrink: 0;
        }
        .dot.pulse {
          animation: blazePulse 1.1s infinite ease-in-out;
        }
        .dot.busy {
          background: #d29922;
        }
        .dot.ok {
          background: #00d4aa;
        }
        .actions {
          display: none;
          align-items: center;
          gap: 6px;
        }
        .actions.show {
          display: inline-flex;
        }
        .pill-btn {
          border: 1px solid rgba(255, 255, 255, 0.16);
          background: #21262d;
          color: #e6edf3;
          border-radius: 999px;
          padding: 4px 9px;
          font-size: 11px;
          font-weight: 600;
          line-height: 1;
          cursor: pointer;
          pointer-events: auto;
        }
        .pill-btn:hover {
          background: #30363d;
        }
        .pill-btn.primary {
          background: #2563eb;
          border-color: #3b82f6;
          color: #ffffff;
        }
        .pill-btn.primary:hover {
          background: #1d4ed8;
        }
        .meter {
          width: 28px;
          height: 5px;
          border-radius: 99px;
          background: #21262d;
          overflow: hidden;
        }
        .meter-fill {
          height: 100%;
          width: 0%;
          background: #f85149;
          transition: width 0.07s linear;
        }
        .stop-hint {
          color: #8b949e;
          font-size: 11px;
          font-weight: 500;
        }
        .gear-btn {
          border: none;
          background: transparent;
          color: #8b949e;
          font-size: 13px;
          line-height: 1;
          padding: 0 2px;
          cursor: pointer;
          pointer-events: auto;
        }
        .gear-btn:hover {
          color: #00d4aa;
        }
        @keyframes blazePulse {
          0%, 100% { opacity: 1; transform: scale(1); }
          50% { opacity: 0.45; transform: scale(0.82); }
        }
      </style>
      <div class="pill" title="Click to stop Blaze ASR dictation">
        <span class="dot pulse"></span>
        <span class="label">Listening…</span>
        <span class="meter"><span class="meter-fill"></span></span>
        <span class="stop-hint">Stop</span>
        <span class="actions">
          <button class="pill-btn primary btn-browser" type="button" title="Switch to Chrome's built-in offline model and start dictating">Use In-Browser</button>
          <button class="pill-btn btn-retry" type="button" title="Retry connecting to Blaze Desktop model">Retry</button>
        </span>
        <button class="gear-btn" type="button" title="Open Blaze ASR Options">⚙</button>
      </div>
    `;

    const pill = shadow.querySelector(".pill");
    const gearBtn = shadow.querySelector(".gear-btn");
    const btnBrowser = shadow.querySelector(".btn-browser");
    const btnRetry = shadow.querySelector(".btn-retry");
    // Prevent stealing focus from the active text input when clicking Stop, Actions, or Options!
    pill.addEventListener("mousedown", (e) => e.preventDefault());
    gearBtn.addEventListener("mousedown", (e) => e.preventDefault());
    btnBrowser.addEventListener("mousedown", (e) => e.preventDefault());
    btnRetry.addEventListener("mousedown", (e) => e.preventDefault());
    gearBtn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      chrome.runtime.sendMessage({ type: "PILL_OPEN_OPTIONS" }).catch(() => {});
    });
    btnBrowser.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      offlineMode = false;
      chrome.runtime.sendMessage({ type: "PILL_SWITCH_TO_BROWSER" }).catch(() => {});
    });
    btnRetry.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      offlineMode = false;
      chrome.runtime.sendMessage({ type: "PILL_RETRY_DESKTOP" }).catch(() => {});
    });
    pill.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (offlineMode) {
        if (pillEl) pillEl.style.display = "none";
        offlineMode = false;
        return;
      }
      chrome.runtime.sendMessage({ type: "PILL_STOP_CLICKED" }).catch(() => {});
    });

    pillInnerEl = pill;
    dotEl = shadow.querySelector(".dot");
    textEl = shadow.querySelector(".label");
    meterWrapEl = shadow.querySelector(".meter");
    meterEl = shadow.querySelector(".meter-fill");
    stopHintEl = shadow.querySelector(".stop-hint");
    actionsEl = shadow.querySelector(".actions");
    pillEl = host;

    document.documentElement.appendChild(host);
    return host;
  }

  function showState(state, text, autoHideMs = 0) {
    if (hideTimer) {
      clearTimeout(hideTimer);
      hideTimer = null;
    }
    const host = ensurePill();
    host.style.display = "block";
    offlineMode = state === "desktop_offline";
    pillInnerEl.className = "pill";
    if (state === "error") pillInnerEl.classList.add("error");
    else if (offlineMode) pillInnerEl.classList.add("warn");

    if (meterWrapEl) meterWrapEl.style.display = offlineMode ? "none" : "";
    if (stopHintEl) stopHintEl.style.display = offlineMode ? "none" : "";
    if (actionsEl) actionsEl.classList.toggle("show", offlineMode);

    dotEl.className = "dot";
    if (state === "recording") {
      dotEl.classList.add("pulse");
    } else if (state === "transcribing" || state === "flushing" || offlineMode) {
      dotEl.classList.add("busy");
    } else if (state === "ok") {
      dotEl.classList.add("ok");
    }
    textEl.textContent = text;
    if (autoHideMs > 0) {
      hideTimer = setTimeout(() => {
        if (pillEl) pillEl.style.display = "none";
        offlineMode = false;
      }, autoHideMs);
    }
  }

  function formatSec(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  // ── Smart Active-Box Plain-Text Insertion ────────────────────────────────
  function findDeepActiveElement(doc) {
    let active = doc && doc.activeElement;
    while (active) {
      if (active.shadowRoot && active.shadowRoot.activeElement) {
        active = active.shadowRoot.activeElement;
        continue;
      }
      if (active.tagName === "IFRAME") {
        try {
          if (active.contentDocument && active.contentDocument.activeElement) {
            active = active.contentDocument.activeElement;
            continue;
          }
        } catch (_) {
          break;
        }
      }
      break;
    }
    return active;
  }

  function insertPlainText(plainText, pressEnter) {
    const target = findDeepActiveElement(document);
    if (!target) {
      navigator.clipboard.writeText(plainText).catch(() => {});
      return { ok: false, copied: true };
    }

    const tag = (target.tagName || "").toUpperCase();
    const isTextInput =
      tag === "TEXTAREA" ||
      (tag === "INPUT" &&
        !["BUTTON", "SUBMIT", "RESET", "CHECKBOX", "RADIO", "FILE", "IMAGE", "RANGE", "COLOR"].includes(
          (target.type || "text").toUpperCase()
        ));

    if (isTextInput && !target.readOnly && !target.disabled) {
      target.focus();
      const start = typeof target.selectionStart === "number" ? target.selectionStart : target.value.length;
      const end = typeof target.selectionEnd === "number" ? target.selectionEnd : target.value.length;
      const nextVal = target.value.slice(0, start) + plainText + target.value.slice(end);
      const proto = tag === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
      if (setter) setter.call(target, nextVal);
      else target.value = nextVal;
      const caret = start + plainText.length;
      try {
        target.setSelectionRange(caret, caret);
      } catch (_) {}
      target.dispatchEvent(new InputEvent("input", { bubbles: true, data: plainText, inputType: "insertText" }));
      target.dispatchEvent(new Event("change", { bubbles: true }));
      if (pressEnter) {
        target.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
      }
      return { ok: true, mode: "input" };
    }

    if (target.isContentEditable) {
      target.focus();
      const inserted = document.execCommand && document.execCommand("insertText", false, plainText);
      if (!inserted) {
        const sel = window.getSelection();
        if (sel && sel.rangeCount > 0) {
          const range = sel.getRangeAt(0);
          range.deleteContents();
          const node = document.createTextNode(plainText);
          range.insertNode(node);
          range.setStartAfter(node);
          range.collapse(true);
          sel.removeAllRanges();
          sel.addRange(range);
          target.dispatchEvent(new InputEvent("input", { bubbles: true, data: plainText, inputType: "insertText" }));
        }
      }
      if (pressEnter) {
        target.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
      }
      return { ok: true, mode: "contenteditable" };
    }

    // Fallback: copy cleanly to clipboard if no box is focused (e.g., canvas editor / Google Docs)
    navigator.clipboard.writeText(plainText).catch(() => {});
    return { ok: false, copied: true };
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg) return false;

    if (msg.type === "PILL_SHOW") {
      const modeTag = msg.flushMode === "live_vad" ? "Live" : "On Stop";
      showState("recording", `${modeTag} · ${formatSec(msg.elapsedSec || 0)}`);
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "PILL_UPDATE") {
      if (msg.state === "recording") {
        showState("recording", msg.elapsedSec !== undefined ? `Listening · ${formatSec(msg.elapsedSec)}` : "Listening…");
      } else if (msg.state === "transcribing" || msg.state === "flushing") {
        showState("transcribing", msg.label || "Processing…");
      }
      return false;
    }

    if (msg.type === "PILL_LEVEL") {
      if (meterEl) meterEl.style.width = `${Math.round((msg.level || 0) * 100)}%`;
      return false;
    }

    if (msg.type === "PILL_INSERT_TEXT") {
      const res = insertPlainText(msg.text || "", Boolean(msg.pressEnter));
      if (res.ok) {
        showState("ok", `✓ ${msg.latencyMs || 0} ms`);
      } else {
        showState("ok", "Copied (Ctrl+V)");
      }
      sendResponse(res);
      return false;
    }

    if (msg.type === "PILL_DESKTOP_OFFLINE") {
      showState("desktop_offline", msg.message || "Desktop offline", 12000);
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "PILL_ERROR") {
      showState("error", String(msg.message || "Error").slice(0, 46), 4500);
      return false;
    }

    if (msg.type === "PILL_HIDE") {
      if (pillEl) pillEl.style.display = "none";
      return false;
    }

    return false;
  });
})();
