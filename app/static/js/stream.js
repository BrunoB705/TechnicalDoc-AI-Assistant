import { clearPendingImage, renderMessageAttachments } from "./attachments.js";
import { addUserMessage, attachResponseSwitcher, loadConversations } from "./conversations.js";
import { appendSourcesDetails, renderWithCitations } from "./markdown.js";
import { $, dom, el, nextMsgId, scrollDown, state } from "./state.js";

/** Parsea un stream SSE de un Response y llama onEvent(event, data) por cada evento. */
export async function readSSE(response, onEvent) {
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

export async function ask(question, topK, imageAttachment = null, options = {}) {
  const generatePdf = Boolean(options.generatePdf);
  const msgId = nextMsgId();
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
  dom.messagesEl.appendChild(bubble);

  let answer = "";
  let retrieved = [];
  let renderRafId = null;
  const started = performance.now();
  const kbSnapshot = state.activeKbId;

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
    state.currentConversationMessages.push({ role: "bot", content: message });
  };

  try {
    if (!state.activeConversationId && !state.readOnlyMode) {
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
        state.activeConversationId = createdConv.id;
      }
    }

    const body = {
      question,
      knowledge_base_id: kbSnapshot,
      pedagogical_mode: state.selectedPedagogicalMode,
      strict_mode: state.isStrictMode,
      llm_profile: state.selectedLlmProfile,
      generate_pdf: generatePdf,
      concise_mode: state.isConciseMode,
    };
    if (topK) body.top_k = topK;
    if (state.activeConversationId) body.conversation_id = state.activeConversationId;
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
        answer += data.token ?? data.delta ?? "";
        scheduleRender();
      } else if (event === "end") {
        if (renderRafId !== null) {
          cancelAnimationFrame(renderRafId);
          renderRafId = null;
        }
        if (data.conversation_id && !state.activeConversationId) {
          state.activeConversationId = data.conversation_id;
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
          state.latestAnswer = botText;
          state.latestQuestion = question;
        }
        state.currentConversationMessages.push({ role: "bot", content: botText });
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
              conversation_id: state.activeConversationId || undefined,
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
        state.currentConversationMessages.push({ role: "bot", content: errMsg });
      }
    });
    if (!textEl.textContent) textEl.textContent = "La respuesta llegó vacía.";
    await loadConversations();
  } catch (e) {
    fail(`No se pudo conectar con el servidor: ${e.message}`);
  }
  scrollDown();
}

export async function submitQuestion() {
  const question = dom.questionEl.value.trim();
  const imageToSend = state.pendingImage;
  if (question.length < 3 && !imageToSend) return;
  const k = parseInt($("top-k").value, 10);
  dom.questionEl.value = "";
  clearPendingImage();
  dom.askBtn.disabled = true;
  if (dom.downloadBtn) dom.downloadBtn.disabled = true;
  const localAttachments = imageToSend
    ? [{ url: imageToSend.previewUrl, filename: imageToSend.filename }]
    : [];
  addUserMessage(question, localAttachments);
  state.currentConversationMessages.push({
    role: "user",
    content: question || "[Imagen adjunta]",
  });
  await ask(question, Number.isInteger(k) ? k : null, imageToSend, { generatePdf: state.isPdfMode });
  dom.askBtn.disabled = false;
  if (dom.downloadBtn) dom.downloadBtn.disabled = state.currentConversationMessages.length === 0;
  dom.questionEl.focus();
}
