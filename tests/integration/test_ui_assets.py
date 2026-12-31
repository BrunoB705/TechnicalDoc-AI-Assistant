def test_index_html_includes_image_attachment_and_lightbox_controls(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert 'id="attach-image-btn"' in html
    assert 'id="image-input"' in html
    assert 'id="image-preview-bar"' in html
    assert 'id="image-lightbox"' in html

    stream_js = client.get("/static/js/stream.js")
    attachments_js = client.get("/static/js/attachments.js")
    assert stream_js.status_code == 200
    assert attachments_js.status_code == 200
    assert "mcp_tool" in stream_js.text
    assert "renderMessageAttachments" in attachments_js.text


def test_index_html_uses_local_vendor_assets_without_cdn(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "cdn.jsdelivr.net" not in resp.text

    for asset in (
        "katex.min.css",
        "katex.min.js",
        "marked.min.js",
        "marked-katex.umd.js",
        "purify.min.js",
    ):
        asset_resp = client.get(f"/static/vendor/{asset}")
        assert asset_resp.status_code == 200, f"Falta asset local {asset}"
        assert len(asset_resp.content) > 0
