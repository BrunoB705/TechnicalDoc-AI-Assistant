import { bindAttachmentEvents, syncImageControlsWithProfile } from "./js/attachments.js";
import { bindConversationEvents, loadConversations, startNewChat } from "./js/conversations.js";
import { bindKbAndDocsEvents, loadKbs, loadDocs, updateKbBanner } from "./js/kb_docs.js";
import {
  downloadTextFile,
  formatConversationForDownload,
  getDownloadFilename,
  initMarkdown,
} from "./js/markdown.js";
import { $, dom, state } from "./js/state.js";
import { submitQuestion } from "./js/stream.js";

initMarkdown();

function setActiveLlmProfile(profile) {
  state.selectedLlmProfile = profile;
  document.querySelectorAll(".llm-chip").forEach((btn) => {
    const active = btn.dataset.llm === profile;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });
  syncImageControlsWithProfile();
}

function applyTheme(theme) {
  const normalized = theme === "espresso" ? "espresso" : "atelier";
  document.documentElement.setAttribute("data-theme", normalized);
  const meta = $("meta-theme-color");
  if (meta) {
    meta.setAttribute("content", normalized === "espresso" ? "#151210" : "#f6f3ec");
  }
  const label = $("theme-toggle-label");
  if (label) {
    label.textContent = normalized === "espresso" ? "Atelier" : "Espresso";
  }
  const btn = $("theme-toggle-btn");
  if (btn) {
    btn.setAttribute(
      "title",
      normalized === "espresso"
        ? "Cambiar a tema claro (Atelier Paper)"
        : "Cambiar a tema oscuro (Espresso Study)"
    );
  }
  try {
    localStorage.setItem("td-theme", normalized);
  } catch (_) {}
}

async function checkHealth() {
  const badge = $("health");
  try {
    const r = await fetch("/health/live");
    const body = r.ok ? await r.json() : {};
    const ok = r.ok && body.status === "ok";
    state.readOnlyMode = Boolean(body.read_only_mode);
    try {
      const pr = await fetch("/llm/profiles");
      if (pr.ok) {
        const pdata = await pr.json();
        const opencodeConfigured = Boolean(pdata.opencode_configured);
        if (Array.isArray(pdata.vision_profiles)) {
          state.visionProfiles = new Set(pdata.vision_profiles);
        }
        const opencodeBtn = document.querySelector('.llm-chip[data-llm="opencode"]');
        if (opencodeBtn) {
          opencodeBtn.disabled = !opencodeConfigured;
          opencodeBtn.title = opencodeConfigured
            ? "Usar OpenCode Go (API Key)"
            : "Configurá OPENCODE_API_KEY en .env para habilitar OpenCode Go";
        }
        if (!state.llmProfileInitialized) {
          const initialProfile =
            pdata.default === "opencode" && opencodeConfigured ? "opencode" : "local";
          setActiveLlmProfile(initialProfile);
          state.llmProfileInitialized = true;
        } else {
          syncImageControlsWithProfile();
        }
      }
    } catch {
      // Si falla la consulta de perfiles, se mantiene el perfil local por defecto
    }
    badge.className = `badge ${ok ? "badge-ok" : "badge-down"}`;
    badge.textContent = ok ? (state.readOnlyMode ? "online · solo lectura" : "online") : "error";
    $("new-kb-btn").disabled = state.readOnlyMode || state.isRetraining;
    $("upload-btn").disabled = state.readOnlyMode || state.isRetraining;
    $("file").disabled = state.readOnlyMode || state.isRetraining;
    const newChatBtn = $("new-chat-btn");
    if (newChatBtn) newChatBtn.disabled = state.readOnlyMode;
    document.querySelectorAll(".conv-del-btn").forEach((btn) => {
      btn.disabled = state.readOnlyMode;
    });
    updateKbBanner();
  } catch {
    badge.className = "badge badge-down";
    badge.textContent = "offline";
  }
}

// Eventos principales del formulario y controles de modo
dom.form?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  await submitQuestion();
});

dom.questionEl?.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    dom.form.requestSubmit();
  }
});

dom.pdfModeChip?.addEventListener("click", () => {
  state.isPdfMode = !state.isPdfMode;
  dom.pdfModeChip.classList.toggle("active", state.isPdfMode);
  dom.pdfModeChip.setAttribute("aria-pressed", String(state.isPdfMode));
});

dom.conciseModeChip?.addEventListener("click", () => {
  state.isConciseMode = !state.isConciseMode;
  dom.conciseModeChip.classList.toggle("active", state.isConciseMode);
  dom.conciseModeChip.setAttribute("aria-pressed", String(state.isConciseMode));
});

dom.downloadBtn?.addEventListener("click", () => {
  if (!state.currentConversationMessages.length) return;
  const conversationText = formatConversationForDownload(state.currentConversationMessages);
  const conv = state.conversationsCatalog.find((c) => c.id === state.activeConversationId);
  const title =
    conv?.title || state.currentConversationMessages.find((m) => m.role === "user")?.content || "";
  const filename = getDownloadFilename(title);
  downloadTextFile(filename, conversationText);
});

document.querySelectorAll(".mode-chip[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-chip[data-mode]").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-checked", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-checked", "true");
    state.selectedPedagogicalMode = btn.dataset.mode || "auto";
  });
});

$("strict-mode-toggle")?.addEventListener("change", (e) => {
  state.isStrictMode = Boolean(e.target.checked);
});

document.querySelectorAll(".llm-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    setActiveLlmProfile(btn.dataset.llm || "local");
  });
});

$("theme-toggle-btn")?.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "espresso" ? "atelier" : "espresso");
});

bindKbAndDocsEvents({ onStartNewChat: startNewChat });
bindConversationEvents();
bindAttachmentEvents();

syncImageControlsWithProfile();
applyTheme(document.documentElement.getAttribute("data-theme") || "atelier");
checkHealth();
setInterval(checkHealth, 15000);
loadKbs("general").then(() => loadDocs());
loadConversations();
dom.questionEl?.focus();
