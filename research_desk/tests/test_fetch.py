import httpx

from desk.fetch import extract_pdf, fetch_page
from desk.grounding import quote_on_page


def make_pdf(lines: list[str], title: str | None = "Speculative Decoding Study", created: str = "D:20240315120000Z") -> bytes:
    """A minimal, valid one-page text PDF (no external tools needed)."""
    ops = ["BT", "/F1 11 Tf", "14 TL", "72 720 Td"]
    for line in lines:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops += [f"({safe}) Tj", "T*"]
    ops.append("ET")
    stream = "\n".join(ops).encode()
    info = f"<< /Title ({title}) /CreationDate ({created}) >>" if title else f"<< /CreationDate ({created}) >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        info.encode(),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info 6 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


PAPER_LINES = [
    "Speculative decoding uses a small draft model to propose several tokens.",
    "The large target model then verifies all proposed tokens in a single for-",
    "ward pass, so the output distribution is unchanged.",
    "On T5-XXL we observe a 2x to 3x speedup in wall-clock latency.",
] * 3


def client_serving(routes: dict[str, httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda req: routes[str(req.url)]), follow_redirects=True)


def test_pdf_is_read_with_metadata_and_rejoined_lines():
    pdf = make_pdf(PAPER_LINES)
    client = client_serving({"https://arxiv.org/pdf/1234": httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})})
    page = fetch_page("https://arxiv.org/pdf/1234", client=client)
    assert page is not None
    assert page.title == "Speculative Decoding Study"
    assert page.published == "2024-03-15"
    assert page.domain == "arxiv.org"
    # Hyphenated line break ("for-" / "ward") is joined, so a quote spanning it still matches.
    assert quote_on_page("verifies all proposed tokens in a single forward pass, so the output distribution is unchanged.", page.text)
    assert quote_on_page("On T5-XXL we observe a 2x to 3x speedup in wall-clock latency.", page.text)


def test_pdf_detected_by_magic_bytes_even_with_wrong_content_type():
    pdf = make_pdf(PAPER_LINES)
    client = client_serving({"https://x.org/file": httpx.Response(200, content=pdf, headers={"content-type": "application/octet-stream"})})
    assert fetch_page("https://x.org/file", client=client) is not None


def test_pdf_without_title_uses_first_line():
    title, text, published = extract_pdf(make_pdf(PAPER_LINES, title=None), "https://x.org/a.pdf")
    assert title.startswith("Speculative decoding uses a small draft model")


def test_empty_or_broken_pdf_returns_none():
    assert extract_pdf(make_pdf(["short"]), "u") is None  # too little text (e.g. a scanned PDF)
    assert extract_pdf(b"%PDF-1.4 garbage", "u") is None


def test_html_still_works_and_errors_return_none():
    paragraphs = "".join(f"<p>Point {i}: speculative decoding speeds up inference by drafting tokens with a small model.</p>" for i in range(10))
    article = f"<html><head><title>Post</title></head><body><article>{paragraphs}</article></body></html>"
    client = client_serving(
        {
            "https://blog.dev/post": httpx.Response(200, text=article, headers={"content-type": "text/html"}),
            "https://blog.dev/missing": httpx.Response(404, text="nope"),
            "https://blog.dev/image": httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"}),
        }
    )
    page = fetch_page("https://blog.dev/post", client=client)
    assert page is not None and "drafting tokens" in page.text
    assert fetch_page("https://blog.dev/missing", client=client) is None
    assert fetch_page("https://blog.dev/image", client=client) is None
