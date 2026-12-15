"use strict";

const $ = (id) => document.getElementById(id);
const messagesEl = $("messages");
const form = $("ask-form");
const questionEl = $("question");
const askBtn = $("ask-btn");
const pdfModeChip = $("pdf-mode-chip");
const conciseModeChip = $("concise-mode-chip");
const downloadBtn = $("download-btn");
const kbSelect = $("kb-select");

let activeKbId = "general";
let kbCatalog = [];
let activeConversationId = null;
let conversationsCatalog = [];
let readOnlyMode = false;
let isRetraining = false;
let currentConversationMessages = [];
let latestAnswer = "";
let latestQuestion = "";
let selectedPedagogicalMode = "auto";
let isStrictMode = false;
let isPdfMode = false;
let isConciseMode = false;
let selectedLlmProfile = "local";
let llmProfileInitialized = false;
let pendingImage = null;
let visionProfiles = new Set(["opencode"]);
let visionNoticeTimer = null;

// Configuración de Markdown (Marked) y fórmulas (KaTeX)
if (typeof marked !== "undefined") {
  if (typeof markedKatex !== "undefined") {
    marked.use(markedKatex({ throwOnError: false, nonStandard: true }));
  }
  marked.setOptions({
    gfm: true,
    breaks: true,
  });
}

// ---------- utilidades ----------
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scrollDown() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function focusCitationTarget(targetId) {
  const target = document.getElementById(targetId);
  if (!target) return;
  const details = target.closest("details");
  if (details) details.open = true;
  target.scrollIntoView({ block: "nearest" });
  target.classList.add("flash");
  setTimeout(() => target.classList.remove("flash"), 1200);
}

function appendSourcesDetails(extra, cited, retrieved, msgId) {
  if (cited.length) {
    const det = el("details", "retrieved");
    det.appendChild(el("summary", null, `Fuentes citadas (${cited.length})`));
    const box = el("div", "sources");
    cited.forEach((s) => box.appendChild(sourceNode(s, msgId)));
    det.appendChild(box);
    extra.appendChild(det);
  }
  const others = retrieved.filter((r) => !cited.some((c) => c.id === r.id));
  if (others.length) {
    const det = el("details", "retrieved");
    det.appendChild(el("summary", null, `Otros fragmentos recuperados (${others.length})`));
    const box = el("div", "sources");
    others.forEach((s) => box.appendChild(sourceNode(s, msgId)));
    det.appendChild(box);
    extra.appendChild(det);
  }
}

/** Recorre los nodos de texto de un elemento renderizado y reemplaza [n] por chips clicables. */
function transformCitationsInDom(root, msgId) {
  const walker = document.createTreeWalker(
    root,
    NodeFilter.SHOW_TEXT,
    {
      acceptNode(node) {
        let parent = node.parentElement;
        while (parent && parent !== root) {
          const tag = parent.tagName;
          if (tag === "CODE" || tag === "PRE" || parent.classList.contains("katex")) {
            return NodeFilter.FILTER_REJECT;
          }
          parent = parent.parentElement;
        }
        return /\[\d+\]/.test(node.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      },
    }
  );

  const textNodes = [];
  while (walker.nextNode()) {
    textNodes.push(walker.currentNode);
  }

  for (const node of textNodes) {
    const parent = node.parentNode;
    if (!parent) continue;
    const parts = node.nodeValue.split(/(\[\d+\])/g);
    const frag = document.createDocumentFragment();
    for (const part of parts) {
      const m = part.match(/^\[(\d+)\]$/);
      if (m) {
        const chip = el("span", "cite", part);
        chip.dataset.target = `${msgId}-src-${m[1]}`;
        chip.addEventListener("click", () => focusCitationTarget(chip.dataset.target));
        frag.appendChild(chip);
      } else if (part) {
        frag.appendChild(document.createTextNode(part));
      }
    }
    parent.replaceChild(frag, node);
  }
}

function renderWithCitationsFallback(container, text, msgId) {
  container.replaceChildren();
  const parts = text.split(/(\[\d+\])/g);
  for (const part of parts) {
    const m = part.match(/^\[(\d+)\]$/);
    if (m) {
      const chip = el("span", "cite", part);
      chip.dataset.target = `${msgId}-src-${m[1]}`;
      chip.addEventListener("click", () => focusCitationTarget(chip.dataset.target));
      container.appendChild(chip);
    } else if (part) {
      container.appendChild(document.createTextNode(part));
    }
  }
}

/** Normaliza delimitadores LaTeX \[...\] y \(...\) a $$...$$ y $...$ para que marked-katex los renderice. */
function normalizeMathDelimiters(text) {
  if (!text) return "";
  const codeBlockRegex = /(```[\s\S]*?```|`[^`\n]+`)/g;
  const parts = text.split(codeBlockRegex);
  for (let i = 0; i < parts.length; i += 2) {
    parts[i] = parts[i]
      .replace(/\\\[([\s\S]*?)\\\]/g, (match, formula) => {
        const trimmed = formula.trim();
        return trimmed.includes("\n") ? `\n$$\n${trimmed}\n$$\n` : `$$${trimmed}$$`;
      })
      .replace(/\\\(([\s\S]*?)\\\)/g, (match, formula) => `$${formula.trim()}$`)
      .replace(/\$\$([\s\S]*?)\$\$/g, (match, formula) => {
        if (formula.includes("\n")) {
          return `\n$$\n${formula.trim()}\n$$\n`;
        }
        return match;
      });
  }
  return parts.join("");
}

/** Renderiza Markdown y KaTeX convirtiendo [n] en chips interactivos. */
function renderWithCitations(container, text, msgId) {
  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    try {
      const normalizedText = normalizeMathDelimiters(text);
      const rawHtml = marked.parse(normalizedText);
      container.innerHTML = DOMPurify.sanitize(rawHtml);
      transformCitationsInDom(container, msgId);
      container.className = "msg-text markdown-body";
      return;
    } catch (e) {
      console.error("Error al renderizar Markdown/KaTeX:", e);
    }
  }
  container.className = "msg-text streaming";
  renderWithCitationsFallback(container, text, msgId);
}

function sourceNode(s, msgId) {
  const node = el("div", "source");
  node.id = `${msgId}-src-${s.id}`;
  const loc = [s.section, s.page != null ? `pág. ${s.page}` : null].filter(Boolean).join(" · ");
  node.appendChild(el("div", "src-head", `[${s.id}] ${s.source}${loc ? " — " + loc : ""}`));
  node.appendChild(el("div", "snippet", s.snippet));
  return node;
}

/** Limpia marcas de citas tipo [1], [4] y normaliza espacios para la descarga en .txt */
function cleanAnswerForDownload(text) {
  if (!text) return "";
  let cleaned = text.replace(/\[\d+\]/g, "");
  cleaned = cleaned.replace(/[ \t]{2,}/g, " ");
  cleaned = cleaned.replace(/ +([,.;:])/g, "$1");
  return cleaned
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")
    .trim();
}

/** Formatea los mensajes de la conversación con prefijos USUARIO: y BOT: para exportar a .txt */
function formatConversationForDownload(messages) {
  if (!messages || !messages.length) return "";
  return messages
    .map((m) => {
      if (m.role === "user") {
        const userContent = (m.content || "").trim();
        return userContent ? `USUARIO: ${userContent}` : "USUARIO:";
      } else {
        const botContent = cleanAnswerForDownload(m.content || "");
        return botContent ? `BOT: ${botContent}` : "BOT:";
      }
    })
    .join("\n\n");
}

function getDownloadFilename(titleOrQuestion) {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}`;
  if (titleOrQuestion) {
    const slug = titleOrQuestion
      .slice(0, 30)
      .toLowerCase()
      .normalize("NFD").replace(/[\u0300-\u036f]/g, "")
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "");
    if (slug) return `conversacion-${slug}-${stamp}.txt`;
  }
  return `conversacion-${stamp}.txt`;
}

function downloadTextFile(filename, content) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

if (typeof window !== "undefined") {
  window.cleanAnswerForDownload = cleanAnswerForDownload;
  window.formatConversationForDownload = formatConversationForDownload;
  window.getDownloadFilename = getDownloadFilename;
  window.normalizeMathDelimiters = normalizeMathDelimiters;
}

// ---------- salud ----------
async function checkHealth() {
  const badge = $("health");
  try {
    const r = await fetch("/health/live");
    const body = r.ok ? await r.json() : {};
    const ok = r.ok && body.status === "ok";
    readOnlyMode = Boolean(body.read_only_mode);
    try {
      const pr = await fetch("/llm/profiles");
      if (pr.ok) {
        const pdata = await pr.json();
        const opencodeConfigured = Boolean(pdata.opencode_configured);
        if (Array.isArray(pdata.vision_profiles)) {
          visionProfiles = new Set(pdata.vision_profiles);
        }
        const opencodeBtn = document.querySelector('.llm-chip[data-llm="opencode"]');
        if (opencodeBtn) {
          opencodeBtn.disabled = !opencodeConfigured;
          opencodeBtn.title = opencodeConfigured
            ? "Usar OpenCode Go (API Key)"
            : "Configurá OPENCODE_API_KEY en .env para habilitar OpenCode Go";
        }
        if (!llmProfileInitialized) {
          const initialProfile =
            pdata.default === "opencode" && opencodeConfigured ? "opencode" : "local";
          setActiveLlmProfile(initialProfile);
          llmProfileInitialized = true;
        } else {
          syncImageControlsWithProfile();
        }
      }
    } catch {
      // Si falla la consulta de perfiles, se mantiene el perfil local por defecto
    }
    badge.className = `badge ${ok ? "badge-ok" : "badge-down"}`;
    badge.textContent = ok ? (readOnlyMode ? "online · solo lectura" : "online") : "error";
    $("new-kb-btn").disabled = readOnlyMode || isRetraining;
    $("upload-btn").disabled = readOnlyMode || isRetraining;
    $("file").disabled = readOnlyMode || isRetraining;
    const newChatBtn = $("new-chat-btn");
    if (newChatBtn) newChatBtn.disabled = readOnlyMode;
    document.querySelectorAll(".conv-del-btn").forEach((btn) => {
      btn.disabled = readOnlyMode;
    });
    updateKbBanner();
  } catch {
    badge.className = "badge badge-down";
    badge.textContent = "offline";
  }
}

// ---------- catálogo de Knowledge Bases ----------
function updateKbBanner() {
  const current = kbCatalog.find((k) => k.id === activeKbId) || {
    id: activeKbId,
    name: activeKbId,
    description: "",
  };
  $("active-kb-name").textContent = current.name;
  $("active-kb-desc").textContent = current.description ? `— ${current.description}` : "";
  $("docs-kb-label").textContent = current.name;
  $("del-kb-btn").disabled = readOnlyMode || activeKbId === "general" || isRetraining;
}

async function loadKbs(selectedId) {
  try {
    const r = await fetch("/knowledge-bases");
    if (!r.ok) return;
    const { knowledge_bases } = await r.json();
    kbCatalog = knowledge_bases || [];
    kbSelect.replaceChildren();
    for (const kb of kbCatalog) {
      const opt = el("option", null, `${kb.name} (${kb.documents} docs)`);
      opt.value = kb.id;
      kbSelect.appendChild(opt);
    }
    if (selectedId && kbCatalog.some((k) => k.id === selectedId)) {
      activeKbId = selectedId;
    } else if (!kbCatalog.some((k) => k.id === activeKbId)) {
      activeKbId = kbCatalog[0]?.id || "general";
    }
    kbSelect.value = activeKbId;
    updateKbBanner();
  } catch {
    /* silencioso en arranque si offline */
  }
}

kbSelect?.addEventListener("change", () => {
  if (isRetraining) return;
  const previousKbId = activeKbId;
  activeKbId = kbSelect.value;
  setStatus("");
  $("retrain-container").hidden = true;
  updateKbBanner();
  loadDocs();
  if (previousKbId !== activeKbId && activeConversationId) {
    startNewChat();
  }
});

$("open-docs-modal-btn")?.addEventListener("click", () => {
  setStatus("");
  $("docs-modal")?.showModal();
  loadDocs();
});

$("close-docs-modal-btn")?.addEventListener("click", () => {
  $("docs-modal")?.close();
});

$("new-kb-btn")?.addEventListener("click", () => {
  $("kb-name").value = "";
  $("kb-desc").value = "";
  $("kb-modal-error").textContent = "";
  $("kb-modal").showModal();
  $("kb-name").focus();
});

$("kb-cancel")?.addEventListener("click", () => $("kb-modal").close());

$("kb-form")?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const name = $("kb-name").value.trim();
  const description = $("kb-desc").value.trim();
  if (!name) return;
  const r = await fetch("/knowledge-bases", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description }),
  });
  if (!r.ok) {
    $("kb-modal-error").textContent = await errorText(r);
    return;
  }
  const created = await r.json();
  $("kb-modal").close();
  await loadKbs(created.id);
  await loadDocs();
  startNewChat();
  setStatus(`Base '${created.name}' creada.`, "ok");
});

$("del-kb-btn")?.addEventListener("click", async () => {
  if (isRetraining || activeKbId === "general") return;
  const current = kbCatalog.find((k) => k.id === activeKbId);
  const label = current ? current.name : activeKbId;
  if (!confirm(`¿Eliminar la base "${label}" y todos sus documentos indexados?`)) return;
  const r = await fetch(`/knowledge-bases/${encodeURIComponent(activeKbId)}`, {
    method: "DELETE",
  });
  if (r.ok) {
    setStatus(`Base "${label}" eliminada.`, "ok");
    await loadKbs("general");
    await loadDocs();
    startNewChat();
  } else {
    setStatus(await errorText(r), "err");
  }
});

// ---------- conversaciones (sidebar) ----------
function renderConversationsList() {
  const list = $("conversations-list");
  if (!list) return;
  list.replaceChildren();
  if (!conversationsCatalog.length) {
    list.appendChild(el("li", "muted", "Sin conversaciones previas."));
    return;
  }
  for (const c of conversationsCatalog) {
    const li = el("li", `conv-item${c.id === activeConversationId ? " active" : ""}`);
    li.dataset.convId = c.id;
    const info = el("div", "conv-info");
    info.appendChild(el("div", "conv-title", c.title));
    info.appendChild(el("div", "conv-meta", `KB: ${c.last_kb_id || "general"} · ${c.message_count ?? 0} msj`));
    const delBtn = el("button", "conv-del-btn", "×");
    delBtn.type = "button";
    delBtn.title = "Eliminar conversación";
    delBtn.setAttribute("aria-label", `Eliminar conversación ${c.title}`);
    delBtn.disabled = readOnlyMode;
    delBtn.addEventListener("click", (ev) => deleteConversation(c, ev));
    li.append(info, delBtn);
    li.addEventListener("click", () => selectConversation(c.id));
    list.appendChild(li);
  }
}

async function loadConversations() {
  try {
    const r = await fetch("/conversations");
    if (!r.ok) return;
    const { conversations } = await r.json();
    conversationsCatalog = conversations || [];
    renderConversationsList();
  } catch {
    /* silencioso en arranque si offline */
  }
}

function startNewChat() {
  activeConversationId = null;
  currentConversationMessages = [];
  clearPendingImage();
  renderConversationsList();
  messagesEl.replaceChildren(
    el("div", "empty", "Hacé una pregunta sobre los documentos de la base seleccionada.")
  );
  messagesEl.firstElementChild.id = "empty-hint";
  latestAnswer = "";
  latestQuestion = "";
  if (downloadBtn) downloadBtn.disabled = true;
  questionEl.focus();
}

function attachResponseSwitcher(extra, textEl, bubble, msgId, opts) {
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

function renderHistoricalBotMessage(m, userQuestion = "") {
  $("empty-hint")?.remove();
  const msgId = `m${++counter}`;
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
        conversation_id: m.conversation_id || activeConversationId || undefined,
        pedagogical_mode: m.pedagogical_mode || "auto",
        strict_mode: false,
        llm_profile: selectedLlmProfile,
        concise_mode: isConciseMode,
      },
    });
  }
  messagesEl.appendChild(bubble);
}

async function selectConversation(convId) {
  try {
    const r = await fetch(`/conversations/${encodeURIComponent(convId)}`);
    if (!r.ok) return;
    const detail = await r.json();
    if (detail.last_kb_id && !kbCatalog.some((k) => k.id === detail.last_kb_id)) {
      setStatus(`La base '${detail.last_kb_id}' de esta conversación ya no existe.`, "warn");
      return;
    }
    activeConversationId = detail.id;
    renderConversationsList();

    if (detail.last_kb_id && kbCatalog.some((k) => k.id === detail.last_kb_id)) {
      activeKbId = detail.last_kb_id;
      kbSelect.value = activeKbId;
      updateKbBanner();
      loadDocs();
    }

    messagesEl.replaceChildren();
    currentConversationMessages = [];
    latestAnswer = "";
    latestQuestion = "";
    let lastUserQuestion = "";
    const msgs = detail.messages || [];
    if (!msgs.length) {
      const empty = el("div", "empty", "Hacé una pregunta sobre los documentos de la base seleccionada.");
      empty.id = "empty-hint";
      messagesEl.appendChild(empty);
    } else {
      for (const m of msgs) {
        if (m.role === "user") {
          lastUserQuestion = m.content || "";
          const attachments = m.attachments || [];
          addUserMessage(lastUserQuestion, attachments);
          currentConversationMessages.push({
            role: "user",
            content: lastUserQuestion || (attachments.length ? "[Imagen adjunta]" : ""),
          });
        } else if (m.role === "assistant") {
          renderHistoricalBotMessage(m, lastUserQuestion);
          const botText = (m.content || m.message || "").trim();
          currentConversationMessages.push({ role: "bot", content: botText });
          if (m.grounded && m.content) {
            latestAnswer = m.content.trim();
            latestQuestion = lastUserQuestion;
          }
        }
      }
    }
    if (downloadBtn) downloadBtn.disabled = currentConversationMessages.length === 0;
    scrollDown();
  } catch (e) {
    console.error("No se pudo cargar la conversación:", e);
  }
}

async function deleteConversation(conv, ev) {
  ev.stopPropagation();
  if (!confirm(`¿Eliminar la conversación "${conv.title}"?`)) return;
  try {
    const r = await fetch(`/conversations/${encodeURIComponent(conv.id)}`, {
      method: "DELETE",
    });
    if (r.ok) {
      if (activeConversationId === conv.id) {
        startNewChat();
      }
      await loadConversations();
    }
  } catch (e) {
    console.error("Error al eliminar conversación:", e);
  }
}

$("new-chat-btn")?.addEventListener("click", () => startNewChat());

// ---------- chat (SSE por fetch) ----------
let counter = 0;

function openImageLightbox(src, alt) {
  const dlg = $("image-lightbox");
  const img = $("lightbox-img");
  if (!dlg || !img || !src) return;
  img.src = src;
  img.alt = alt || "Imagen adjunta";
  dlg.showModal();
}

function renderMessageAttachments(container, attachments) {
  if (!attachments || !attachments.length) return;
  const attBox = el("div", "msg-attachments");
  for (const att of attachments) {
    if (!att?.url) continue;
    if (att.mime_type === "application/pdf") {
      const card = el("div", "pdf-attachment-card");
      card.appendChild(el("span", "pdf-attachment-badge", "PDF"));
      const info = el("div", "pdf-attachment-info");
      info.appendChild(el("span", "pdf-attachment-name", att.filename || "documento.pdf"));
      card.appendChild(info);
      const actions = el("div", "pdf-attachment-actions");
      const openLink = el("a", "pdf-attachment-link", "Abrir");
      openLink.href = att.url;
      openLink.target = "_blank";
      openLink.rel = "noopener";
      const dlLink = el("a", "pdf-attachment-link primary", "Descargar");
      dlLink.href = att.url.startsWith("data:") ? att.url : `${att.url}?download=true`;
      dlLink.download = att.filename || "documento.pdf";
      actions.append(openLink, dlLink);
      card.appendChild(actions);
      attBox.appendChild(card);
      continue;
    }
    const thumb = document.createElement("img");
    thumb.className = "msg-thumb";
    thumb.src = att.url;
    thumb.alt = att.filename || "Imagen adjunta";
    thumb.loading = "lazy";
    thumb.addEventListener("click", () => openImageLightbox(att.url, thumb.alt));
    attBox.appendChild(thumb);
  }
  container.appendChild(attBox);
}

function addUserMessage(text, attachments = []) {
  $("empty-hint")?.remove();
  const bubble = el("div", "msg user");
  renderMessageAttachments(bubble, attachments);
  if (text) {
    bubble.appendChild(el("div", null, text));
  }
  messagesEl.appendChild(bubble);
  scrollDown();
}

/** Parsea un stream SSE de un Response y llama onEvent(event, data) por cada evento. */
async function readSSE(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message";
      const dataLines = [];
      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) continue;
      try {
        onEvent(event, JSON.parse(dataLines.join("\n")));
      } catch (e) {
        console.error("Evento SSE inválido", raw, e);
      }
    }
  }
}

async function ask(question, topK, imageAttachment = null, options = {}) {
  const generatePdf = Boolean(options.generatePdf);
  const msgId = `m${++counter}`;
  const bubble = el("div", "msg bot");
  const textEl = el(
    "div",
    "msg-text streaming",
    generatePdf
      ? "Generando documento PDF..."
      : (imageAttachment ? "Analizando imagen..." : "Buscando en apuntes...")
  );
  const extra = el("div");
  bubble.append(textEl, extra);
  messagesEl.appendChild(bubble);

  let answer = "";
  let retrieved = [];
  let renderRafId = null;
  const started = performance.now();
  const kbSnapshot = activeKbId;

  const scheduleRender = () => {
    if (renderRafId !== null) return;
    renderRafId = requestAnimationFrame(() => {
      renderRafId = null;
      renderWithCitations(textEl, answer, msgId);
      scrollDown();
    });
  };

  const fail = (message) => {
    if (renderRafId !== null) {
      cancelAnimationFrame(renderRafId);
      renderRafId = null;
    }
    bubble.classList.add("error");
    textEl.textContent = message;
    currentConversationMessages.push({ role: "bot", content: message });
  };

  try {
    if (!activeConversationId && !readOnlyMode) {
      const convResp = await fetch("/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: (question || "Consulta con imagen").slice(0, 60),
          knowledge_base_id: kbSnapshot,
        }),
      });
      if (convResp.ok) {
        const createdConv = await convResp.json();
        activeConversationId = createdConv.id;
      }
    }

    const body = {
      question,
      knowledge_base_id: kbSnapshot,
      pedagogical_mode: selectedPedagogicalMode,
      strict_mode: isStrictMode,
      llm_profile: selectedLlmProfile,
      generate_pdf: generatePdf,
      concise_mode: isConciseMode,
    };
    if (topK) body.top_k = topK;
    if (activeConversationId) body.conversation_id = activeConversationId;
    if (imageAttachment) {
      body.image = {
        data_base64: imageAttachment.data_base64,
        mime_type: imageAttachment.mime_type,
        filename: imageAttachment.filename,
      };
    }
    const resp = await fetch("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!resp.ok) {
      let detail = `Error ${resp.status}`;
      try {
        const j = await resp.json();
        detail = j.detail
          ? typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)
          : detail;
      } catch { /* sin cuerpo JSON */ }
      return fail(detail);
    }

    await readSSE(resp, (event, data) => {
      if (event === "status") {
        if (!answer) {
          textEl.textContent = data.message || "Procesando...";
        }
      } else if (event === "retrieved") {
        retrieved = data.retrieved || [];
        textEl.textContent = "Generando respuesta...";
      } else if (event === "token") {
        answer += data.token;
        scheduleRender();
      } else if (event === "end") {
        if (renderRafId !== null) {
          cancelAnimationFrame(renderRafId);
          renderRafId = null;
        }
        if (data.conversation_id && !activeConversationId) {
          activeConversationId = data.conversation_id;
        }
        const finalText = typeof data.answer === "string" && data.answer ? data.answer : answer;
        let botText = "";
        if (!data.grounded) {
          bubble.classList.add("warn");
          botText = data.message || "No se pudo verificar la respuesta con los documentos.";
          textEl.textContent = botText;
        } else {
          botText = finalText.trim();
          renderWithCitations(textEl, botText, msgId);
          latestAnswer = botText;
          latestQuestion = question;
        }
        currentConversationMessages.push({ role: "bot", content: botText });
        const cited = data.sources || [];
        appendSourcesDetails(extra, cited, retrieved, msgId);
        const secs = ((performance.now() - started) / 1000).toFixed(1);
        let metaText = `${secs} s · KB: ${kbSnapshot}`;
        if (data.pedagogical_mode && data.pedagogical_mode !== "auto") {
          metaText += ` · Modo: ${data.pedagogical_mode}`;
        }
        if (data.strict_mode) {
          metaText += ` · 🔒 Estricto`;
        }
        extra.appendChild(el("div", "meta", metaText));
        if (data.attachments && data.attachments.length) {
          renderMessageAttachments(extra, data.attachments);
        }
        if (data.reason === "visual_direct") {
          extra.appendChild(
            el(
              "div",
              "visual-direct-badge",
              "👁️ Análisis visual directo (sin coincidencias en la KB)"
            )
          );
        } else if (data.reason === "mcp_tool") {
          extra.appendChild(el("div", "visual-direct-badge", "⚡ Circuito generado vía MCP"));
        }
        if (data.verification_data && Object.keys(data.verification_data).length > 0) {
          extra.appendChild(el("div", "verification-badge", "✓ Cálculo verificado"));
        }
        if (!data.grounded && !data.strict_mode) {
          attachResponseSwitcher(extra, textEl, bubble, msgId, {
            kbText: botText,
            altText: "",
            strictMode: Boolean(data.strict_mode),
            requestPayload: {
              question: body.question,
              knowledge_base_id: kbSnapshot,
              conversation_id: activeConversationId || undefined,
              pedagogical_mode: body.pedagogical_mode,
              strict_mode: false,
              llm_profile: body.llm_profile,
              image: body.image,
              concise_mode: body.concise_mode,
            },
          });
        }
      } else if (event === "error") {
        bubble.classList.add(data.reason ? "warn" : "error");
        const errMsg = data.message || data.detail || "Error al procesar la consulta.";
        textEl.textContent = errMsg;
        currentConversationMessages.push({ role: "bot", content: errMsg });
      }
    });
    if (!textEl.textContent) textEl.textContent = "La respuesta llegó vacía.";
    await loadConversations();
  } catch (e) {
    fail(`No se pudo conectar con el servidor: ${e.message}`);
  }
  scrollDown();
}

async function submitQuestion() {
  const question = questionEl.value.trim();
  const imageToSend = pendingImage;
  if (question.length < 3 && !imageToSend) return;
  const k = parseInt($("top-k").value, 10);
  questionEl.value = "";
  clearPendingImage();
  askBtn.disabled = true;
  if (downloadBtn) downloadBtn.disabled = true;
  const localAttachments = imageToSend
    ? [{ url: imageToSend.previewUrl, filename: imageToSend.filename }]
    : [];
  addUserMessage(question, localAttachments);
  currentConversationMessages.push({
    role: "user",
    content: question || "[Imagen adjunta]",
  });
  await ask(question, Number.isInteger(k) ? k : null, imageToSend, { generatePdf: isPdfMode });
  askBtn.disabled = false;
  if (downloadBtn) downloadBtn.disabled = currentConversationMessages.length === 0;
  questionEl.focus();
}

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  await submitQuestion();
});

pdfModeChip?.addEventListener("click", () => {
  isPdfMode = !isPdfMode;
  pdfModeChip.classList.toggle("active", isPdfMode);
  pdfModeChip.setAttribute("aria-pressed", String(isPdfMode));
});

conciseModeChip?.addEventListener("click", () => {
  isConciseMode = !isConciseMode;
  conciseModeChip.classList.toggle("active", isConciseMode);
  conciseModeChip.setAttribute("aria-pressed", String(isConciseMode));
});

downloadBtn?.addEventListener("click", () => {
  if (!currentConversationMessages.length) return;
  const conversationText = formatConversationForDownload(currentConversationMessages);
  const conv = conversationsCatalog.find((c) => c.id === activeConversationId);
  const title = conv?.title || currentConversationMessages.find((m) => m.role === "user")?.content || "";
  const filename = getDownloadFilename(title);
  downloadTextFile(filename, conversationText);
});

questionEl.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    form.requestSubmit();
  }
});

// ---------- documentos de la KB activa ----------
const statusEl = $("upload-status");
let statusTimer = null;

function setStatus(text, kind, autoDismissMs = (kind === "ok" ? 3500 : 0)) {
  if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = null;
  }
  statusEl.classList.remove("fade-out");
  statusEl.textContent = text;
  statusEl.className = `status ${kind || ""}`;
  if (!text) return;

  if (autoDismissMs > 0) {
    statusTimer = setTimeout(() => {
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

$("file")?.addEventListener("change", () => {
  setStatus("");
  $("retrain-container").hidden = true;
});

async function errorText(resp) {
  try {
    const j = await resp.json();
    if (typeof j.detail === "string") return j.detail;
    if (Array.isArray(j.detail)) return j.detail.map((d) => d.msg).join("; ");
  } catch { /* sin JSON */ }
  return `Error ${resp.status}`;
}

async function loadDocs() {
  const list = $("docs-list");
  try {
    const r = await fetch(`/knowledge-bases/${encodeURIComponent(activeKbId)}/documents`);
    if (!r.ok) throw new Error(await errorText(r));
    const { total, documents } = await r.json();
    $("docs-count").textContent = `(${total})`;
    list.replaceChildren();
    if (!documents.length) {
      list.appendChild(el("li", "muted", "Sin documentos indexados en esta base."));
      return;
    }
    for (const d of documents) {
      const li = el("li");
      const info = el("div");
      info.appendChild(el("div", "doc-name", d.source));
      const pages = d.pages ? ` · ${d.pages} pág.` : "";
      let dateMeta = "";
      if (d.created_at) {
        try {
          const dt = new Date(d.created_at);
          if (!isNaN(dt.getTime())) {
            const pad = (n) => String(n).padStart(2, "0");
            dateMeta = ` · ${pad(dt.getDate())}/${pad(dt.getMonth() + 1)}/${dt.getFullYear()} ${pad(dt.getHours())}:${pad(dt.getMinutes())}`;
          }
        } catch { /* ignorar */ }
      }
      info.appendChild(el("div", "doc-meta", `${d.file_type} · ${d.chunks} chunks${pages}${dateMeta}`));
      const del = el("button", "danger", "Borrar");
      del.type = "button";
      del.disabled = readOnlyMode || isRetraining;
      del.addEventListener("click", () => deleteDoc(d));
      li.append(info, del);
      list.appendChild(li);
    }
  } catch (e) {
    list.replaceChildren(el("li", "muted", `No se pudo cargar la lista: ${e.message}`));
  }
}

async function deleteDoc(d) {
  if (isRetraining) return;
  if (!confirm(`¿Borrar "${d.source}" de la base "${activeKbId}"?`)) return;
  const url = `/knowledge-bases/${encodeURIComponent(activeKbId)}/documents/${encodeURIComponent(d.doc_id)}`;
  const r = await fetch(url, { method: "DELETE" });
  if (r.ok) setStatus(`Borrado: ${d.source}`, "ok");
  else setStatus(await errorText(r), "err");
  await loadKbs(activeKbId);
  await loadDocs();
}

function uploadWithRetrainingProgress(file, kbId) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const fd = new FormData();
    fd.append("file", file);

    const retrainContainer = $("retrain-container");
    const retrainSpinner = $("retrain-spinner");
    const retrainStatusText = $("retrain-status-text");
    const retrainPct = $("retrain-pct");
    const retrainBar = $("retrain-progress-bar");
    const retrainDetail = $("retrain-detail");

    retrainContainer.hidden = false;
    retrainSpinner?.classList.remove("hidden");
    retrainBar.className = "retrain-progress-fill";
    retrainBar.style.width = "0%";
    retrainPct.textContent = "0%";
    retrainStatusText.textContent = "Reentrenando base de conocimiento...";
    retrainDetail.textContent = "Subiendo archivo...";

    let progress = 0;
    let timer = null;

    function setVisualProgress(pct, detail, statusText) {
      progress = pct;
      retrainBar.style.width = `${pct}%`;
      retrainPct.textContent = `${pct}%`;
      if (detail) retrainDetail.textContent = detail;
      if (statusText) retrainStatusText.textContent = statusText;
    }

    // Subida de red (0% a 35%)
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        const netPct = Math.min(35, Math.round((ev.loaded / ev.total) * 35));
        setVisualProgress(netPct, `Subiendo ${file.name} (${Math.round(ev.loaded / 1024)} KB)...`);
      }
    };

    // Al terminar la transferencia HTTP, el backend extrae texto y computa embeddings (reentrenamiento)
    xhr.upload.onload = () => {
      setVisualProgress(40, "Extrayendo contenido del documento...", "Reentrenando base de conocimiento...");
      timer = setInterval(() => {
        if (progress < 60) {
          setVisualProgress(progress + 5, "Extrayendo texto y dividiendo en fragmentos...");
        } else if (progress < 85) {
          setVisualProgress(progress + 3, "Reentrenando: generando embeddings vectoriales...");
        } else if (progress < 95) {
          setVisualProgress(progress + 1, "Indexando vectores en la base de conocimiento...");
        }
      }, 250);
    };

    xhr.onload = () => {
      clearInterval(timer);
      if (xhr.status >= 200 && xhr.status < 300) {
        let data = {};
        try {
          data = JSON.parse(xhr.responseText);
        } catch { /* fallback */ }
        setVisualProgress(100, `Documento "${data.source || file.name}" indexado (${data.chunks || 0} chunks).`, "¡Reentrenamiento completado!");
        retrainBar.classList.add("success");
        retrainSpinner?.classList.add("hidden");
        resolve(data);
      } else {
        retrainBar.classList.add("error");
        retrainSpinner?.classList.add("hidden");
        let errMsg = `Error ${xhr.status}`;
        try {
          const j = JSON.parse(xhr.responseText);
          if (typeof j.detail === "string") errMsg = j.detail;
          else if (Array.isArray(j.detail)) errMsg = j.detail.map((d) => d.msg).join("; ");
        } catch { /* fallback */ }
        retrainStatusText.textContent = "Error al reentrenar";
        retrainDetail.textContent = errMsg;
        reject(new Error(errMsg));
      }
    };

    xhr.onerror = () => {
      clearInterval(timer);
      retrainBar.classList.add("error");
      retrainSpinner?.classList.add("hidden");
      retrainStatusText.textContent = "Error de conexión";
      retrainDetail.textContent = "No se pudo conectar con el backend.";
      reject(new Error("Error de red"));
    };

    xhr.open("POST", `/knowledge-bases/${encodeURIComponent(kbId)}/documents`);
    xhr.send(fd);
  });
}

$("upload-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (isRetraining) return;
  const fileInput = $("file");
  const file = fileInput.files[0];
  if (!file) return;
  const btn = $("upload-btn");
  isRetraining = true;
  btn.disabled = true;
  fileInput.disabled = true;
  $("del-kb-btn").disabled = true;
  $("new-kb-btn").disabled = true;
  setStatus("");
  try {
    const d = await uploadWithRetrainingProgress(file, activeKbId);
    setStatus(`Indexado: ${d.source} (${d.chunks} chunks)`, "ok", 3500);
    fileInput.value = "";
    setTimeout(() => {
      const container = $("retrain-container");
      const bar = $("retrain-progress-bar");
      if (bar?.classList.contains("success") && container) {
        container.hidden = true;
      }
    }, 3500);
  } catch (e) {
    setStatus(e.message, "err");
  } finally {
    isRetraining = false;
    btn.disabled = readOnlyMode;
    fileInput.disabled = readOnlyMode;
    $("new-kb-btn").disabled = readOnlyMode;
    updateKbBanner();
    await loadKbs(activeKbId);
    await loadDocs();
  }
});

checkHealth();
setInterval(checkHealth, 15000);
loadKbs("general").then(() => loadDocs());
loadConversations();
questionEl.focus();

// Controles del Modo Pedagógico y Modo Estricto
document.querySelectorAll(".mode-chip[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-chip[data-mode]").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-checked", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-checked", "true");
    selectedPedagogicalMode = btn.dataset.mode || "auto";
  });
});

$("strict-mode-toggle")?.addEventListener("change", (e) => {
  isStrictMode = Boolean(e.target.checked);
});

function isVisionEnabled() {
  return visionProfiles.has(selectedLlmProfile);
}

function showVisionNotice(text) {
  const elNotice = $("vision-notice");
  if (!elNotice) return;
  if (visionNoticeTimer) clearTimeout(visionNoticeTimer);
  elNotice.textContent = text;
  elNotice.hidden = false;
  visionNoticeTimer = setTimeout(() => {
    elNotice.hidden = true;
    elNotice.textContent = "";
  }, 3500);
}

function clearPendingImage() {
  pendingImage = null;
  const bar = $("image-preview-bar");
  const thumb = $("image-preview-thumb");
  const meta = $("image-preview-meta");
  const input = $("image-input");
  if (bar) bar.hidden = true;
  if (thumb) thumb.removeAttribute("src");
  if (meta) meta.textContent = "";
  if (input) input.value = "";
}

function syncImageControlsWithProfile() {
  const enabled = isVisionEnabled();
  const btn = $("attach-image-btn");
  if (btn) {
    btn.disabled = !enabled;
    btn.title = enabled
      ? "Adjuntar imagen (clic, Ctrl+V o arrastrar)"
      : "Disponible solo con OpenCode Go";
  }
  if (!enabled && pendingImage) {
    clearPendingImage();
    showVisionNotice("Se quitó la imagen adjunta: esta función solo está disponible en OpenCode Go.");
  }
}

async function compressImageFile(file) {
  const MAX_SIDE = 1024;
  let bitmap = null;
  let imgEl = null;
  let objUrl = null;
  try {
    let width;
    let height;
    if (typeof createImageBitmap === "function") {
      bitmap = await createImageBitmap(file);
      width = bitmap.width;
      height = bitmap.height;
    } else {
      objUrl = URL.createObjectURL(file);
      imgEl = await new Promise((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = reject;
        im.src = objUrl;
      });
      width = imgEl.naturalWidth || imgEl.width;
      height = imgEl.naturalHeight || imgEl.height;
    }

    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap || imgEl, 0, 0, targetW, targetH);

    let dataUri = canvas.toDataURL("image/webp", 0.82);
    let outMime = "image/webp";
    if (!dataUri.startsWith("data:image/webp")) {
      dataUri = canvas.toDataURL("image/jpeg", 0.85);
      outMime = "image/jpeg";
    }
    const commaIdx = dataUri.indexOf(",");
    const dataBase64 = commaIdx >= 0 ? dataUri.slice(commaIdx + 1) : dataUri;
    const sizeBytes = Math.round((dataBase64.length * 3) / 4);
    const ext = outMime === "image/webp" ? "webp" : "jpg";
    const baseName = (file.name || "captura").replace(/\.[^.]+$/, "");
    return {
      data_base64: dataBase64,
      mime_type: outMime,
      filename: `${baseName}.${ext}`,
      previewUrl: dataUri,
      sizeBytes,
    };
  } finally {
    if (bitmap && typeof bitmap.close === "function") bitmap.close();
    if (objUrl) URL.revokeObjectURL(objUrl);
  }
}

async function handleImageFile(file) {
  if (!file) return;
  if (!isVisionEnabled()) {
    showVisionNotice("Adjuntar imágenes solo está disponible con el perfil OpenCode Go.");
    return;
  }
  if (!file.type || !file.type.startsWith("image/")) {
    showVisionNotice("Solo se admiten archivos de imagen (PNG, JPEG, WEBP o GIF).");
    return;
  }
  try {
    const compressed = await compressImageFile(file);
    pendingImage = compressed;
    const bar = $("image-preview-bar");
    const thumb = $("image-preview-thumb");
    const meta = $("image-preview-meta");
    if (thumb) thumb.src = compressed.previewUrl;
    if (meta) {
      const kb = Math.max(1, Math.round(compressed.sizeBytes / 1024));
      meta.textContent = `${compressed.filename} · ~${kb} KB (${compressed.mime_type.replace("image/", "").toUpperCase()})`;
    }
    if (bar) bar.hidden = false;
  } catch (e) {
    console.error("Error al procesar imagen:", e);
    showVisionNotice("No se pudo procesar la imagen seleccionada.");
  }
}

$("attach-image-btn")?.addEventListener("click", () => {
  if (!isVisionEnabled()) {
    showVisionNotice("Adjuntar imágenes solo está disponible con el perfil OpenCode Go.");
    return;
  }
  $("image-input")?.click();
});

$("image-input")?.addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (file) handleImageFile(file);
});

$("remove-image-btn")?.addEventListener("click", () => {
  clearPendingImage();
});

questionEl.addEventListener("paste", (ev) => {
  const items = ev.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type && item.type.startsWith("image/")) {
      ev.preventDefault();
      const file = item.getAsFile();
      if (file) handleImageFile(file);
      return;
    }
  }
});

form.addEventListener("dragover", (ev) => {
  if (!ev.dataTransfer?.types?.includes("Files")) return;
  ev.preventDefault();
  if (isVisionEnabled()) form.classList.add("drag-over");
});

form.addEventListener("dragleave", () => {
  form.classList.remove("drag-over");
});

form.addEventListener("drop", (ev) => {
  form.classList.remove("drag-over");
  const file = ev.dataTransfer?.files?.[0];
  if (!file || !file.type?.startsWith("image/")) return;
  ev.preventDefault();
  handleImageFile(file);
});

$("lightbox-close")?.addEventListener("click", () => $("image-lightbox")?.close());
$("image-lightbox")?.addEventListener("click", (ev) => {
  if (ev.target === $("image-lightbox")) $("image-lightbox")?.close();
});

function setActiveLlmProfile(profile) {
  selectedLlmProfile = profile;
  document.querySelectorAll(".llm-chip").forEach((btn) => {
    const active = btn.dataset.llm === profile;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });
  syncImageControlsWithProfile();
}

document.querySelectorAll(".llm-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    setActiveLlmProfile(btn.dataset.llm || "local");
  });
});

syncImageControlsWithProfile();

// Selector de tema dual: Atelier Paper (claro) / Espresso Study (oscuro)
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

applyTheme(document.documentElement.getAttribute("data-theme") || "atelier");

$("theme-toggle-btn")?.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "espresso" ? "atelier" : "espresso");
});
