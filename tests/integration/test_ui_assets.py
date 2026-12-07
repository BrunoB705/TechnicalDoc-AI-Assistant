def test_index_html_includes_image_attachment_and_lightbox_controls(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert 'id="attach-image-btn"' in html
    assert 'id="image-input"' in html
    assert 'id="image-preview-bar"' in html
    assert 'id="image-lightbox"' in html

    js = client.get("/static/app.js").text
    assert "mcp_tool" in js
    assert "renderMessageAttachments" in js
