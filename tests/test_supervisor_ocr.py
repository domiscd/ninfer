"""Exercise a staged supervisor with a healthy local lighton-ocr sidecar.

Run with Python 3.11 and --url http://127.0.0.1:18099. Creates a two-page PDF
in memory and sends one synthetic page through the model. No files are uploaded
from disk, and the test never starts or restarts any process.
"""

import argparse
from http.client import HTTPConnection
import json
import struct
from urllib.parse import urlsplit


def document() -> bytes:
    # A blank portrait page and a labelled landscape page. Different page
    # shapes make a one-based indexing error visible before invoking the model.
    text = b"BT /F1 38 Tf 48 175 Td (INVOICE 4827) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 600] /Resources << >> >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 300] /Contents 5 0 R "
        b"/Resources << /Font << /F1 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(text), text),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (i, obj)
    xref = len(pdf)
    pdf += b"xref\n0 7\n0000000000 65535 f \n"
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return pdf + b"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Loopback URL of the staged supervisor")
    url = urlsplit(parser.parse_args().url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port:
        parser.error("Specify http://127.0.0.1:<staging port>")

    def post(path, media, body, status=200, *, control=True):
        headers = {"Content-Type": media}
        if control:
            headers["X-NInfer-Supervisor"] = "1"
        conn = HTTPConnection(url.hostname, url.port, timeout=45)
        try:
            conn.request("POST", "/api/ocr/" + path, body, headers)
            response = conn.getresponse()
            data = response.read()
            assert response.status == status, (path, response.status, data[:200])
            assert "no-store" in response.getheader("Cache-Control", ""), path
            if status != 200:
                assert json.loads(data)["error"]["message"]
            return response.headers, data
        finally:
            conn.close()

    pdf = document()
    preview = "pdf?page=1&max_edge=1540"
    post(preview, "application/pdf", pdf, 403, control=False)
    post("recognize", "image/png", b"blocked", 403, control=False)
    post("recognize", "application/json", b"{}", 415)
    post("recognize", "image/png", b"invalid", 400)
    post(preview, "application/pdf", b"invalid", 400)
    for query in ["page=0&max_edge=1540", "page=3&max_edge=1540", "page=1&max_edge=4096"]:
        post("pdf?" + query, "application/pdf", pdf, 400)

    def render(page, edge, dimensions):
        path = f"pdf?page={page}&max_edge={edge}"
        headers, png = post(path, "application/pdf", pdf)
        assert headers.get_content_type() == "image/png" and headers["X-OCR-Pages"] == "2"
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack_from(">II", png, 16) == dimensions
        return png

    render(1, 1540, (770, 1540))
    page = render(2, 2200, (2200, 1100))
    post("recognize?max_tokens=8192", "image/png", page, 400)
    post("recognize?max_tokens=3072&max_tokens=6144", "image/png", page, 400)
    headers, stream = post("recognize", "image/png", page)
    assert headers.get_content_type() == "text/event-stream"
    events = [line[5:].strip() for line in stream.splitlines() if line.startswith(b"data:")]
    assert events and events.pop() == b"[DONE]"
    chunks = [json.loads(event) for event in events]
    assert all(chunk["model"] == "lighton-ocr-3-0.8b" for chunk in chunks)
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    result = "".join(choice["delta"].get("content") or "" for choice in choices)
    assert "4827" in result, result
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["stop"]
    usage = chunks[-1]["usage"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0
    print("OCR controls, page rendering, recognition, finish reason and usage passed", usage)


if __name__ == "__main__":
    main()
