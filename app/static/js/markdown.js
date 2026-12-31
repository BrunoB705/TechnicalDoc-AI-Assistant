import { el } from "./state.js";

// Configuración de Markdown (Marked) y fórmulas (KaTeX)
export function initMarkdown() {
  if (typeof marked !== "undefined") {
    if (typeof markedKatex !== "undefined") {
      marked.use(markedKatex({ throwOnError: false, nonStandard: true }));
    }
    marked.setOptions({
      gfm: true,
      breaks: true,
    });
  }
}

export function focusCitationTarget(targetId) {
  const target = document.getElementById(targetId);
  if (!target) return;
  const details = target.closest("details");
  if (details) details.open = true;
  target.scrollIntoView({ block: "nearest" });
  target.classList.add("flash");
  setTimeout(() => target.classList.remove("flash"), 1200);
}

export function sourceNode(s, msgId) {
  const node = el("div", "source");
  node.id = `${msgId}-src-${s.id}`;
  const loc = [s.section, s.page != null ? `pág. ${s.page}` : null].filter(Boolean).join(" · ");
  node.appendChild(el("div", "src-head", `[${s.id}] ${s.source}${loc ? " — " + loc : ""}`));
  node.appendChild(el("div", "snippet", s.snippet));
  return node;
}

export function appendSourcesDetails(extra, cited, retrieved, msgId) {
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
export function transformCitationsInDom(root, msgId) {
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

export function renderWithCitationsFallback(container, text, msgId) {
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
export function normalizeMathDelimiters(text) {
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
export function renderWithCitations(container, text, msgId) {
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

/** Limpia marcas de citas tipo [1], [4] y normaliza espacios para la descarga en .txt */
export function cleanAnswerForDownload(text) {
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
export function formatConversationForDownload(messages) {
  if (!messages || !messages.length) return "";
  return messages
    .map((m) => {
      if (m.role === "user") {
        const userContent = (m.content || "").trim();
        return userContent ? `USUARIO: ${userContent}` : "USUARIO:";
      }
      const botContent = cleanAnswerForDownload(m.content || "");
      return botContent ? `BOT: ${botContent}` : "BOT:";
    })
    .join("\n\n");
}

export function getDownloadFilename(titleOrQuestion) {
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

export function downloadTextFile(filename, content) {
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
