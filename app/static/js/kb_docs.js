import { $, dom, el, errorText, setStatus, state } from "./state.js";

export function updateKbBanner() {
  const current = state.kbCatalog.find((k) => k.id === state.activeKbId) || {
    id: state.activeKbId,
    name: state.activeKbId,
    description: "",
  };
  $("active-kb-name").textContent = current.name;
  $("active-kb-desc").textContent = current.description ? `— ${current.description}` : "";
  $("docs-kb-label").textContent = current.name;
  $("del-kb-btn").disabled = state.readOnlyMode || state.activeKbId === "general" || state.isRetraining;
}

export async function loadKbs(selectedId) {
  try {
    const r = await fetch("/knowledge-bases");
    if (!r.ok) return;
    const { knowledge_bases } = await r.json();
    state.kbCatalog = knowledge_bases || [];
    dom.kbSelect.replaceChildren();
    for (const kb of state.kbCatalog) {
      const opt = el("option", null, `${kb.name} (${kb.documents} docs)`);
      opt.value = kb.id;
      dom.kbSelect.appendChild(opt);
    }
    if (selectedId && state.kbCatalog.some((k) => k.id === selectedId)) {
      state.activeKbId = selectedId;
    } else if (!state.kbCatalog.some((k) => k.id === state.activeKbId)) {
      state.activeKbId = state.kbCatalog[0]?.id || "general";
    }
    dom.kbSelect.value = state.activeKbId;
    updateKbBanner();
  } catch {
    /* silencioso en arranque si offline */
  }
}

export async function loadDocs() {
  const list = $("docs-list");
  try {
    const r = await fetch(`/knowledge-bases/${encodeURIComponent(state.activeKbId)}/documents`);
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
      del.disabled = state.readOnlyMode || state.isRetraining;
      del.addEventListener("click", () => deleteDoc(d));
      li.append(info, del);
      list.appendChild(li);
    }
  } catch (e) {
    list.replaceChildren(el("li", "muted", `No se pudo cargar la lista: ${e.message}`));
  }
}

export async function deleteDoc(d) {
  if (state.isRetraining) return;
  if (!confirm(`¿Borrar "${d.source}" de la base "${state.activeKbId}"?`)) return;
  const url = `/knowledge-bases/${encodeURIComponent(state.activeKbId)}/documents/${encodeURIComponent(d.doc_id)}`;
  const r = await fetch(url, { method: "DELETE" });
  if (r.ok) setStatus(`Borrado: ${d.source}`, "ok");
  else setStatus(await errorText(r), "err");
  await loadKbs(state.activeKbId);
  await loadDocs();
}

export function uploadWithRetrainingProgress(file, kbId) {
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

export function bindKbAndDocsEvents({ onStartNewChat }) {
  dom.kbSelect?.addEventListener("change", () => {
    if (state.isRetraining) return;
    const previousKbId = state.activeKbId;
    state.activeKbId = dom.kbSelect.value;
    setStatus("");
    $("retrain-container").hidden = true;
    updateKbBanner();
    loadDocs();
    if (previousKbId !== state.activeKbId && state.activeConversationId) {
      onStartNewChat();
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
    onStartNewChat();
    setStatus(`Base '${created.name}' creada.`, "ok");
  });

  $("del-kb-btn")?.addEventListener("click", async () => {
    if (state.isRetraining || state.activeKbId === "general") return;
    const current = state.kbCatalog.find((k) => k.id === state.activeKbId);
    const label = current ? current.name : state.activeKbId;
    if (!confirm(`¿Eliminar la base "${label}" y todos sus documentos indexados?`)) return;
    const r = await fetch(`/knowledge-bases/${encodeURIComponent(state.activeKbId)}`, {
      method: "DELETE",
    });
    if (r.ok) {
      setStatus(`Base "${label}" eliminada.`, "ok");
      await loadKbs("general");
      await loadDocs();
      onStartNewChat();
    } else {
      setStatus(await errorText(r), "err");
    }
  });

  $("file")?.addEventListener("change", () => {
    setStatus("");
    $("retrain-container").hidden = true;
  });

  $("upload-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (state.isRetraining) return;
    const fileInput = $("file");
    const file = fileInput.files[0];
    if (!file) return;
    const btn = $("upload-btn");
    state.isRetraining = true;
    btn.disabled = true;
    fileInput.disabled = true;
    $("del-kb-btn").disabled = true;
    $("new-kb-btn").disabled = true;
    setStatus("");
    try {
      const d = await uploadWithRetrainingProgress(file, state.activeKbId);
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
      state.isRetraining = false;
      btn.disabled = state.readOnlyMode;
      fileInput.disabled = state.readOnlyMode;
      $("new-kb-btn").disabled = state.readOnlyMode;
      updateKbBanner();
      await loadKbs(state.activeKbId);
      await loadDocs();
    }
  });
}
