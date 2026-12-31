import { clearPendingImage, renderMessageAttachments } from "./attachments.js";
import { loadDocs, updateKbBanner } from "./kb_docs.js";
import { appendSourcesDetails, renderWithCitations } from "./markdown.js";
import { $, dom, el, nextMsgId, scrollDown, setStatus, state } from "./state.js";

export function renderConversationsList() {
  const list = $("conversations-list");
  if (!list) return;
  list.replaceChildren();
  if (!state.conversationsCatalog.length) {
    list.appendChild(el("li", "muted", "Sin conversaciones previas."));
    return;
  }
  for (const c of state.conversationsCatalog) {
    const li = el("li", `conv-item${c.id === state.activeConversationId ? " active" : ""}`);
    li.dataset.convId = c.id;
    const info = el("div", "conv-info");
    info.appendChild(el("div", "conv-title", c.title));
    info.appendChild(el("div", "conv-meta", `KB: ${c.last_kb_id || "general"} · ${c.message_count ?? 0} msj`));
    const delBtn = el("button", "conv-del-btn", "×");
    delBtn.type = "button";
    delBtn.title = "Eliminar conversación";
    delBtn.setAttribute("aria-label", `Eliminar conversación ${c.title}`);
    delBtn.disabled = state.readOnlyMode;
    delBtn.addEventListener("click", (ev) => deleteConversation(c, ev));
    li.append(info, delBtn);
    li.addEventListener("click", () => selectConversation(c.id));
    list.appendChild(li);
  }
}

export async function loadConversations() {
  try {
    const r = await fetch("/conversations");
    if (!r.ok) return;
    const { conversations } = await r.json();
    state.conversationsCatalog = conversations || [];
    renderConversationsList();
  } catch {
    /* silencioso en arranque si offline */
  }
}

export function startNewChat() {
  state.activeConversationId = null;
  state.currentConversationMessages = [];
  clearPendingImage();
  renderConversationsList();
  dom.messagesEl.replaceChildren(
    el("div", "empty", "Hacé una pregunta sobre los documentos de la base seleccionada.")
  );
  dom.messagesEl.firstElementChild.id = "empty-hint";
  state.latestAnswer = "";
  state.latestQuestion = "";
  if (dom.downloadBtn) dom.downloadBtn.disabled = true;
  dom.questionEl.focus();
}

export function attachResponseSwitcher(extra, textEl, bubble, msgId, opts) {
  if (opts.strictMode) return;
  const kbText = (opts.kbText || "").trim() || "No se encontró evidencia suficiente en la documentación.";
  let cachedAlt = (opts.altText || "").trim();
  let activeIndex = 0;
  let isLoading = false;

  const wrap = el("div", "resp-switcher");
  const prevBtn = el("button", "resp-switch-btn", "‹");
  prevBtn.type = "button";
  prevBtn.title = "Respuesta 1: Solo KB";
  const label = el("span", "resp-switch-label", "1 / 2 · Solo KB");
  const nextBtn = el("button", "resp-switch-btn", "›");
  nextBtn.type = "button";
  nextBtn.title = "Respuesta 2: Conocimiento del LLM + KB";
  wrap.append(prevBtn, label, nextBtn);

  const badge = el(
    "div",
    "llm-fallback-badge",
    "🧠 Respuesta asistida por LLM (sin respaldo completo en la KB)"
  );
  badge.hidden = true;
  extra.append(wrap, badge);

  const syncView = () => {
    if (activeIndex === 0) {
      bubble.classList.add("warn");
      textEl.textContent = kbText;
      label.textContent = "1 / 2 · Solo KB";
      prevBtn.disabled = true;
      nextBtn.disabled = isLoading;
      badge.hidden = true;
    } else {
      bubble.classList.remove("warn");
      renderWithCitations(textEl, cachedAlt, msgId);
      label.textContent = "2 / 2 · KB + LLM";
      prevBtn.disabled = isLoading;
      nextBtn.disabled = true;
      badge.hidden = false;
    }
  };

  prevBtn.addEventListener("click", () => {
    if (isLoading || activeIndex === 0) return;
    activeIndex = 0;
    syncView();
  });

  nextBtn.addEventListener("click", async () => {
    if (isLoading || activeIndex === 1) return;
    if (!cachedAlt) {
      isLoading = true;
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      label.textContent = "Generando con LLM...";
      try {
        const resp = await fetch("/query/fallback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(opts.requestPayload),
        });
        const data = await resp.json();
        if (!resp.ok || !data.grounded || !data.answer) {
          throw new Error(data.detail || data.message || "No se pudo generar la alternativa.");
        }
        cachedAlt = data.answer.trim();
        activeIndex = 1;
      } catch (err) {
        setStatus(err.message || "Error al generar respuesta alternativa.", "warn");
        activeIndex = 0;
      } finally {
        isLoading = false;
      }
    } else {
      activeIndex = 1;
    }
    syncView();
    scrollDown();
  });

  syncView();
}

export function addUserMessage(text, attachments = []) {
  $("empty-hint")?.remove();
  const bubble = el("div", "msg user");
  renderMessageAttachments(bubble, attachments);
  if (text) {
    bubble.appendChild(el("div", null, text));
  }
  dom.messagesEl.appendChild(bubble);
  scrollDown();
}

export function renderHistoricalBotMessage(m, userQuestion = "") {
  $("empty-hint")?.remove();
  const msgId = nextMsgId();
  const bubble = el("div", "msg bot");
  const textEl = el("div", "msg-text");
  const extra = el("div");
  bubble.append(textEl, extra);

  const text = (m.content || "").trim();
  if (!m.grounded) {
    bubble.classList.add("warn");
    textEl.textContent = text || m.message || "No se pudo verificar la respuesta con los documentos.";
  } else {
    renderWithCitations(textEl, text, msgId);
  }

  const cited = m.sources || [];
  const retrieved = m.retrieved || [];
  appendSourcesDetails(extra, cited, retrieved, msgId);
  const kbId = m.knowledge_base_id || "general";
  let metaInfo = `KB: ${kbId}`;
  if (m.pedagogical_mode && m.pedagogical_mode !== "auto") {
    metaInfo += ` · Modo: ${m.pedagogical_mode}`;
  }
  if (m.strict_mode) {
    metaInfo += ` · 🔒 Estricto`;
  }
  extra.appendChild(el("div", "meta", metaInfo));
  if (m.attachments && m.attachments.length) {
    renderMessageAttachments(extra, m.attachments);
  }
  if (m.reason === "visual_direct") {
    extra.appendChild(
      el("div", "visual-direct-badge", "👁️ Análisis visual directo (sin coincidencias en la KB)")
    );
  } else if (m.reason === "mcp_tool") {
    extra.appendChild(el("div", "visual-direct-badge", "⚡ Circuito generado vía MCP"));
  }
  if (!m.grounded && !m.strict_mode && userQuestion) {
    attachResponseSwitcher(extra, textEl, bubble, msgId, {
      kbText: text || m.message || "No se pudo verificar la respuesta con los documentos.",
      altText: m.alternative_answer || "",
      strictMode: Boolean(m.strict_mode),
      requestPayload: {
        question: userQuestion,
        knowledge_base_id: kbId,
        conversation_id: m.conversation_id || state.activeConversationId || undefined,
        pedagogical_mode: m.pedagogical_mode || "auto",
        strict_mode: false,
        llm_profile: state.selectedLlmProfile,
        concise_mode: state.isConciseMode,
      },
    });
  }
  dom.messagesEl.appendChild(bubble);
}

export async function selectConversation(convId) {
  try {
    const r = await fetch(`/conversations/${encodeURIComponent(convId)}`);
    if (!r.ok) return;
    const detail = await r.json();
    if (detail.last_kb_id && !state.kbCatalog.some((k) => k.id === detail.last_kb_id)) {
      setStatus(`La base '${detail.last_kb_id}' de esta conversación ya no existe.`, "warn");
      return;
    }
    state.activeConversationId = detail.id;
    renderConversationsList();

    if (detail.last_kb_id && state.kbCatalog.some((k) => k.id === detail.last_kb_id)) {
      state.activeKbId = detail.last_kb_id;
      dom.kbSelect.value = state.activeKbId;
      updateKbBanner();
      loadDocs();
    }

    dom.messagesEl.replaceChildren();
    state.currentConversationMessages = [];
    state.latestAnswer = "";
    state.latestQuestion = "";
    let lastUserQuestion = "";
    const msgs = detail.messages || [];
    if (!msgs.length) {
      const empty = el("div", "empty", "Hacé una pregunta sobre los documentos de la base seleccionada.");
      empty.id = "empty-hint";
      dom.messagesEl.appendChild(empty);
    } else {
      for (const m of msgs) {
        if (m.role === "user") {
          lastUserQuestion = m.content || "";
          const attachments = m.attachments || [];
          addUserMessage(lastUserQuestion, attachments);
          state.currentConversationMessages.push({
            role: "user",
            content: lastUserQuestion || (attachments.length ? "[Imagen adjunta]" : ""),
          });
        } else if (m.role === "assistant") {
          renderHistoricalBotMessage(m, lastUserQuestion);
          const botText = (m.content || m.message || "").trim();
          state.currentConversationMessages.push({ role: "bot", content: botText });
          if (m.grounded && m.content) {
            state.latestAnswer = m.content.trim();
            state.latestQuestion = lastUserQuestion;
          }
        }
      }
    }
    if (dom.downloadBtn) dom.downloadBtn.disabled = state.currentConversationMessages.length === 0;
    scrollDown();
  } catch (e) {
    console.error("No se pudo cargar la conversación:", e);
  }
}

export async function deleteConversation(conv, ev) {
  ev.stopPropagation();
  if (!confirm(`¿Eliminar la conversación "${conv.title}"?`)) return;
  try {
    const r = await fetch(`/conversations/${encodeURIComponent(conv.id)}`, {
      method: "DELETE",
    });
    if (r.ok) {
      if (state.activeConversationId === conv.id) {
        startNewChat();
      }
      await loadConversations();
    }
  } catch (e) {
    console.error("Error al eliminar conversación:", e);
  }
}

export function bindConversationEvents() {
  $("new-chat-btn")?.addEventListener("click", () => startNewChat());
}
