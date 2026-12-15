#!/usr/bin/env python3
"""Free web search and document-reading tools for FInfer Chat.

Invoked by the Rust frontend as:
    python scripts/finfer_tools.py <web_search|arxiv_search|fetch_url>
with a JSON request body on stdin. Prints one JSON object on stdout.
No API keys are required: Bing RSS, arXiv API, and direct HTTP(S) fetching
(with optional `pdftotext` for PDFs) are used.
"""

from __future__ import annotations

import html
from html.parser import HTMLParser
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET

import requests

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36 FinferTools/1.0"
)
TIMEOUT = (6, 20)
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024


def _clamp(value, lo: int, hi: int, default: int) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(lo, min(hi, value))


def _session(trust_env: bool) -> requests.Session:
    s = requests.Session()
    s.trust_env = trust_env
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
    return s


def _request(method: str, url: str, **kwargs) -> requests.Response:
    """Try the environment proxy first (if configured), then direct."""
    last_error: Exception | None = None
    for trust_env in (True, False):
        session = _session(trust_env)
        try:
            resp = session.request(method, url, timeout=TIMEOUT, **kwargs)
            resp._finfer_session = session  # type: ignore[attr-defined]
            return resp
        except requests.RequestException as exc:
            last_error = exc
            session.close()
    raise RuntimeError(f"request failed: {last_error}")


def _close(resp: requests.Response) -> None:
    session = getattr(resp, "_finfer_session", None)
    if session is not None:
        session.close()


def _clean(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_tags(value: str) -> str:
    value = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", value)
    value = re.sub(r"(?s)<[^>]+>", " ", value)
    return _clean(value)


def web_search(query: str, max_results: int = 5) -> dict:
    query = (query or "").strip()
    if not query:
        return {"error": "query is required"}
    max_results = _clamp(max_results, 1, 10, 5)
    # Bing RSS needs no API key and is easy to parse. Fall back to DuckDuckGo
    # Lite HTML if Bing returns no items.
    results = []
    try:
        resp = _request(
            "GET",
            "https://www.bing.com/search",
            params={"q": query, "format": "rss", "count": max_results},
            headers={"User-Agent": USER_AGENT},
        )
        try:
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item")[:max_results]:
                    title = _strip_tags(item.findtext("title") or "")
                    link = (item.findtext("link") or "").strip()
                    snippet = _strip_tags(item.findtext("description") or "")
                    if title or link:
                        results.append({"title": title, "url": link, "snippet": snippet[:500]})
        finally:
            _close(resp)
    except Exception:
        pass
    if not results:
        try:
            resp = _request(
                "GET",
                "https://lite.duckduckgo.com/lite/",
                params={"q": query},
                headers={"User-Agent": USER_AGENT},
            )
            try:
                if resp.status_code == 200:
                    text = resp.text
                    links = re.findall(
                        r'<a[^>]+class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                        text,
                        flags=re.S,
                    )
                    snippets = re.findall(r'<td[^>]*class="result-snippet"[^>]*>(.*?)</td>', text, flags=re.S)
                    for i, (url, title) in enumerate(links[:max_results]):
                        results.append(
                            {
                                "title": _strip_tags(title),
                                "url": html.unescape(url),
                                "snippet": _strip_tags(snippets[i]) if i < len(snippets) else "",
                            }
                        )
            finally:
                _close(resp)
        except Exception:
            pass
    return {"query": query, "results": results, "engine": "bing-rss/duckduckgo"}


def arxiv_search(query: str, max_results: int = 5) -> dict:
    query = (query or "").strip()
    if not query:
        return {"error": "query is required"}
    max_results = _clamp(max_results, 1, 10, 5)
    params = {"max_results": max_results}
    if re.fullmatch(r"(?:arxiv:)?\d{4}\.\d{4,5}(?:v\d+)?", query, flags=re.I):
        params["id_list"] = re.sub(r"^arxiv:", "", query, flags=re.I)
    else:
        # Quote multi-word queries so arXiv matches the phrase instead of
        # returning hundreds of thousands of OR matches.
        phrase = query if len(query.split()) == 1 else f'"{query}"'
        params["search_query"] = f"all:{phrase}"
    resp = _request(
        "GET",
        "https://export.arxiv.org/api/query",
        params=params,
        headers={"User-Agent": USER_AGENT},
    )
    try:
        if resp.status_code != 200:
            return {"error": f"arXiv returned HTTP {resp.status_code}"}
        root = ET.fromstring(resp.content)
    finally:
        _close(resp)
    entries = root.findall("{http://www.w3.org/2005/Atom}entry")
    if not entries and "search_query" in params and len(query.split()) > 1:
        fallback = dict(params)
        fallback["search_query"] = f"all:{query.split()[0]}"
        resp = _request(
            "GET",
            "https://export.arxiv.org/api/query",
            params=fallback,
            headers={"User-Agent": USER_AGENT},
        )
        try:
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
        finally:
            _close(resp)
    ns = {
        "a": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    results = []
    for entry in root.findall("a:entry", ns):
        raw_id = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id.rsplit("/", 1)[-1]
        title = _clean(" ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split()))
        summary = _clean(entry.findtext("a:summary", default="", namespaces=ns) or "")
        authors = [
            (a.findtext("a:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("a:author", ns)
        ]
        authors = [a for a in authors if a]
        published = (entry.findtext("a:published", default="", namespaces=ns) or "").strip()
        updated = (entry.findtext("a:updated", default="", namespaces=ns) or "").strip()
        abs_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else ""
        for link in entry.findall("a:link", ns):
            if link.attrib.get("title") == "pdf" and link.attrib.get("href"):
                pdf_url = link.attrib["href"]
        results.append(
            {
                "id": arxiv_id,
                "title": title,
                "authors": authors[:12],
                "published": published,
                "updated": updated,
                "summary": summary[:2000],
                "abs_url": abs_url,
                "pdf_url": pdf_url,
            }
        )
    total = root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults", default="")
    return {"query": query, "total": total, "results": results}


class _HtmlTextExtractor(HTMLParser):
    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article",
        "header", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
    }
    SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
        elif tag in self.SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        elif tag in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip_depth == 0:
            self.parts.append(data)


def _html_to_text(raw: str) -> tuple[str, str]:
    parser = _HtmlTextExtractor()
    try:
        parser.feed(raw)
        parser.close()
    except Exception:
        pass
    text = _clean("".join(parser.parts))
    title = _clean("".join(parser.title_parts))
    return title, text


def _pdf_to_text(data: bytes) -> str:
    fd, tmp_path = tempfile.mkstemp(prefix="finfer-tool-", suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        proc = subprocess.run(
            ["pdftotext", "-layout", "-q", tmp_path, "-"],
            capture_output=True,
            timeout=40,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip() or "pdftotext failed")
        return proc.stdout.decode("utf-8", "replace")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _docx_to_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        xml_files = [n for n in names if n == "word/document.xml"]
        if not xml_files:
            raise RuntimeError("DOCX has no word/document.xml")
        root = ET.fromstring(zf.read(xml_files[0]))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = []
    for para in root.findall(".//w:p", ns):
        texts = [t.text or "" for t in para.findall(".//w:t", ns)]
        if texts:
            paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _pptx_to_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        slides = sorted(
            [n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=lambda n: int(re.search(r"(\d+)", n).group(1)),
        )
        chunks = []
        for name in slides:
            root = ET.fromstring(zf.read(name))
            texts = [el.text or "" for el in root.iter() if el.tag.endswith("}t")]
            if texts:
                chunks.append(" ".join(texts))
    return "\n\n".join(chunks)


def _is_public_url(url: str) -> tuple[bool, str]:
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "only http/https URLs are supported"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "URL has no hostname"
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        return False, "local/private network URLs are blocked"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        return False, f"DNS resolution failed: {exc}"
    for info in infos:
        ip_text = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if not ip.is_global:
            return False, f"local/private network URLs are blocked ({ip_text})"
    return True, ""


def fetch_url(url: str, max_chars: int = 4000) -> dict:
    url = (url or "").strip()
    if not url:
        return {"error": "url is required"}
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url
    ok, reason = _is_public_url(url)
    if not ok:
        return {"error": reason}
    max_chars = _clamp(max_chars, 500, 12000, 4000)
    resp = _request(
        "GET",
        url,
        stream=True,
        allow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
    )
    try:
        status = resp.status_code
        final_url = resp.url
        content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if status >= 400:
            return {"error": f"URL returned HTTP {status}"}
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                return {"error": "document exceeds 20 MB download limit"}
            chunks.append(chunk)
        data = b"".join(chunks)
    finally:
        _close(resp)

    lower_url = final_url.lower()
    suffix = Path(lower_url.split("?", 1)[0]).suffix.lower()
    is_pdf = (
        "pdf" in content_type
        or suffix == ".pdf"
        or data[:5] == b"%PDF-"
    )
    format_name = "text"
    title = ""
    if is_pdf:
        format_name = "pdf"
        text = _pdf_to_text(data)
        for line in text.splitlines():
            stripped = line.strip()
            if len(stripped) >= 8 and not stripped.lower().startswith("arxiv"):
                title = stripped[:240]
                break
    elif content_type in ("text/html", "application/xhtml+xml") or suffix in (".html", ".htm"):
        format_name = "html"
        raw = data.decode(resp.encoding or "utf-8", errors="replace")
        if not raw.strip():
            raw = data.decode("utf-8", errors="replace")
        title, text = _html_to_text(raw)
    elif content_type in (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ) or suffix == ".docx":
        format_name = "docx"
        text = _docx_to_text(data)
    elif content_type in (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ) or suffix == ".pptx":
        format_name = "pptx"
        text = _pptx_to_text(data)
    else:
        format_name = "text"
        try:
            text = data.decode(resp.encoding or "utf-8", errors="replace")
        except Exception:
            text = data.decode("utf-8", errors="replace")
        text = _clean(text)
    text = _clean(text)
    truncated = len(text) > max_chars
    return {
        "url": url,
        "final_url": final_url,
        "status": status,
        "content_type": content_type,
        "format": format_name,
        "title": title,
        "chars": len(text),
        "truncated": truncated,
        "text": text[:max_chars],
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        raw = sys.stdin.read().strip()
        body = json.loads(raw) if raw else {}
        if not isinstance(body, dict):
            body = {}
        if action == "web_search":
            result = web_search(body.get("query", ""), body.get("max_results", 5))
        elif action == "arxiv_search":
            result = arxiv_search(body.get("query", ""), body.get("max_results", 5))
        elif action == "fetch_url":
            result = fetch_url(body.get("url", ""), body.get("max_chars", 4000))
        else:
            result = {"error": f"unknown action: {action}"}
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
