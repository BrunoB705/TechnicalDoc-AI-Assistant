import { $, dom, el, state } from "./state.js";

export function openImageLightbox(src, alt) {
  const dlg = $("image-lightbox");
  const img = $("lightbox-img");
  if (!dlg || !img || !src) return;
  img.src = src;
  img.alt = alt || "Imagen adjunta";
  dlg.showModal();
}

export function renderMessageAttachments(container, attachments) {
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

export function isVisionEnabled() {
  return state.visionProfiles.has(state.selectedLlmProfile);
}

export function showVisionNotice(text) {
  const elNotice = $("vision-notice");
  if (!elNotice) return;
  if (state.visionNoticeTimer) clearTimeout(state.visionNoticeTimer);
  elNotice.textContent = text;
  elNotice.hidden = false;
  state.visionNoticeTimer = setTimeout(() => {
    elNotice.hidden = true;
    elNotice.textContent = "";
  }, 3500);
}

export function clearPendingImage() {
  state.pendingImage = null;
  const bar = $("image-preview-bar");
  const thumb = $("image-preview-thumb");
  const meta = $("image-preview-meta");
  const input = $("image-input");
  if (bar) bar.hidden = true;
  if (thumb) thumb.removeAttribute("src");
  if (meta) meta.textContent = "";
  if (input) input.value = "";
}

export function syncImageControlsWithProfile() {
  const enabled = isVisionEnabled();
  const btn = $("attach-image-btn");
  if (btn) {
    btn.disabled = !enabled;
    btn.title = enabled
      ? "Adjuntar imagen (clic, Ctrl+V o arrastrar)"
      : "Disponible solo con OpenCode Go";
  }
  if (!enabled && state.pendingImage) {
    clearPendingImage();
    showVisionNotice("Se quitó la imagen adjunta: esta función solo está disponible en OpenCode Go.");
  }
}

export async function compressImageFile(file) {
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

export async function handleImageFile(file) {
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
    state.pendingImage = compressed;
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

export function bindAttachmentEvents() {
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

  dom.questionEl?.addEventListener("paste", (ev) => {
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

  dom.form?.addEventListener("dragover", (ev) => {
    if (!ev.dataTransfer?.types?.includes("Files")) return;
    ev.preventDefault();
    if (isVisionEnabled()) dom.form.classList.add("drag-over");
  });

  dom.form?.addEventListener("dragleave", () => {
    dom.form.classList.remove("drag-over");
  });

  dom.form?.addEventListener("drop", (ev) => {
    dom.form.classList.remove("drag-over");
    const file = ev.dataTransfer?.files?.[0];
    if (!file || !file.type?.startsWith("image/")) return;
    ev.preventDefault();
    handleImageFile(file);
  });

  $("lightbox-close")?.addEventListener("click", () => $("image-lightbox")?.close());
  $("image-lightbox")?.addEventListener("click", (ev) => {
    if (ev.target === $("image-lightbox")) $("image-lightbox")?.close();
  });
}
