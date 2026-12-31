_UI_JS_MODULES = (
    "/static/app.js",
    "/static/js/state.js",
    "/static/js/markdown.js",
    "/static/js/attachments.js",
    "/static/js/kb_docs.js",
    "/static/js/conversations.js",
    "/static/js/stream.js",
)


def _get_ui_js_bundle(client) -> str:
    chunks: list[str] = []
    for path in _UI_JS_MODULES:
        resp = client.get(path)
        assert resp.status_code == 200, f"Módulo UI no servido: {path}"
        assert "javascript" in resp.headers["content-type"], f"Content-Type inválido en {path}"
        chunks.append(resp.text)
    return "\n".join(chunks)


def test_index_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "TechnicalDoc AI Assistant" in r.text
    assert 'type="module"' in r.text


def test_static_assets_are_served(client):
    js = _get_ui_js_bundle(client)
    assert "/query/stream" in js
    css = client.get("/static/style.css")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]


def test_static_missing_asset_404(client):
    assert client.get("/static/nope.js").status_code == 404


def test_api_routes_still_work_with_ui_mounted(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200


def test_ui_has_conversations_sidebar_and_docs_modal(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert 'id="new-chat-btn"' in html
    assert 'id="conversations-list"' in html
    assert 'id="docs-modal"' in html
    assert 'id="open-docs-modal-btn"' in html
    assert 'id="upload-form"' in html
    assert 'id="docs-list"' in html


def test_app_js_handles_conversations_api(client):
    js = _get_ui_js_bundle(client)
    assert "/conversations" in js
    assert "activeConversationId" in js


def test_ui_has_download_conversation_button(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert 'id="download-btn"' in html
    assert "Descargar conversación (.txt)" in html


def test_app_js_downloads_full_conversation_with_user_and_bot_prefixes(client):
    js = _get_ui_js_bundle(client)
    assert "formatConversationForDownload" in js
    assert "USUARIO:" in js
    assert "BOT:" in js
    assert "currentConversationMessages" in js


def test_app_js_guards_upload_and_mutations_during_retraining(client):
    js = _get_ui_js_bundle(client)
    assert "isRetraining" in js
    assert "readOnlyMode || state.isRetraining" in js


def test_app_js_resets_conversation_on_kb_change(client):
    js = _get_ui_js_bundle(client)
    assert "onStartNewChat()" in js
    assert "previousKbId !== state.activeKbId" in js


def test_app_js_resets_conversation_on_kb_creation_and_deletion_and_guards_orphan_kb(client):
    js = _get_ui_js_bundle(client)
    assert "ya no existe" in js


def test_app_js_normalizes_latex_math_delimiters(client):
    js = _get_ui_js_bundle(client)
    assert "normalizeMathDelimiters" in js
    assert "window.normalizeMathDelimiters" in js
