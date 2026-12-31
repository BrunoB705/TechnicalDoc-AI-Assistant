export const $ = (id) => document.getElementById(id);

export const dom = {
  get messagesEl() { return $("messages"); },
  get form() { return $("ask-form"); },
  get questionEl() { return $("question"); },
  get askBtn() { return $("ask-btn"); },
  get pdfModeChip() { return $("pdf-mode-chip"); },
  get conciseModeChip() { return $("concise-mode-chip"); },
  get downloadBtn() { return $("download-btn"); },
  get kbSelect() { return $("kb-select"); },
  get statusEl() { return $("upload-status"); },
};

export const state = {
  activeKbId: "general",
  kbCatalog: [],
  activeConversationId: null,
  conversationsCatalog: [],
  readOnlyMode: false,
  isRetraining: false,
  currentConversationMessages: [],
  latestAnswer: "",
  latestQuestion: "",
  selectedPedagogicalMode: "auto",
  isStrictMode: false,
  isPdfMode: false,
  isConciseMode: false,
  selectedLlmProfile: "local",
  llmProfileInitialized: false,
  pendingImage: null,
  visionProfiles: new Set(["opencode"]),
  visionNoticeTimer: null,
  counter: 0,
  statusTimer: null,
};

export function nextMsgId() {
  return `m${++state.counter}`;
}

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function scrollDown() {
  if (dom.messagesEl) {
    dom.messagesEl.scrollTop = dom.messagesEl.scrollHeight;
  }
}

export async function errorText(resp) {
  try {
    const j = await resp.json();
    if (typeof j.detail === "string") return j.detail;
    if (Array.isArray(j.detail)) return j.detail.map((d) => d.msg).join("; ");
  } catch { /* sin JSON */ }
  return `Error ${resp.status}`;
}

export function setStatus(text, kind, autoDismissMs = (kind === "ok" ? 3500 : 0)) {
  const statusEl = dom.statusEl;
  if (!statusEl) return;
  if (state.statusTimer) {
    clearTimeout(state.statusTimer);
    state.statusTimer = null;
  }
  statusEl.classList.remove("fade-out");
  statusEl.textContent = text;
  statusEl.className = `status ${kind || ""}`;
  if (!text) return;

  if (autoDismissMs > 0) {
    state.statusTimer = setTimeout(() => {
      statusEl.classList.add("fade-out");
      setTimeout(() => {
        if (statusEl.classList.contains("fade-out")) {
          statusEl.textContent = "";
          statusEl.className = "status";
          statusEl.classList.remove("fade-out");
        }
      }, 400);
    }, autoDismissMs);
  }
}
