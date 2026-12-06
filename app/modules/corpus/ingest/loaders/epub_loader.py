"""EPUB loader — stdlib only (zipfile + XML + HTML strip), no external epub dependency.

An EPUB is a zip: container.xml → the OPF (spine = reading order) → XHTML documents. We read the
spine in order (one Page per spine document) and pull chapter titles from the NCX / nav so the
``epub`` structure detector can map real chapter boundaries. EPUB always has a text layer.
"""

from __future__ import annotations

import posixpath
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

from ..models import LoadedDoc, Page


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._buf: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        if tag in ("p", "div", "br", "h1", "h2", "h3", "h4", "li"):
            self._buf.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self._buf.append(data)

    def text(self) -> str:
        return "".join(self._buf)


def _strip_html(html: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(html)
    except Exception:  # noqa: BLE001
        return html
    return p.text()


class EpubLoader:
    exts = (".epub",)

    def load(self, path: str) -> LoadedDoc:
        with zipfile.ZipFile(path) as z:
            opf_path = self._opf_path(z)
            opf_dir = posixpath.dirname(opf_path)
            manifest, spine = self._parse_opf(z, opf_path)
            titles = self._nav_titles(z, opf_dir, manifest)

            pages: list[Page] = []
            for i, idref in enumerate(spine):
                href = manifest.get(idref)
                if not href:
                    continue
                full = posixpath.normpath(posixpath.join(opf_dir, href))
                try:
                    html = z.read(full).decode("utf-8", "replace")
                except KeyError:
                    continue
                pages.append(Page(i, _strip_html(html), has_text_layer=True))

        return LoadedDoc(fmt="epub", pages=pages, meta={"path": path, "toc_titles": titles})

    # ---- OPF / NCX parsing ------------------------------------------------
    @staticmethod
    def _opf_path(z: zipfile.ZipFile) -> str:
        root = ET.fromstring(z.read("META-INF/container.xml"))
        ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
        return root.find(".//c:rootfile", ns).attrib["full-path"]

    @staticmethod
    def _parse_opf(z: zipfile.ZipFile, opf_path: str):
        root = ET.fromstring(z.read(opf_path))
        ns = {"o": "http://www.idpf.org/2007/opf"}
        manifest = {}
        for it in root.findall(".//o:manifest/o:item", ns):
            manifest[it.attrib["id"]] = it.attrib["href"]
        spine = [it.attrib["idref"] for it in root.findall(".//o:spine/o:itemref", ns)]
        return manifest, spine

    @staticmethod
    def _nav_titles(z: zipfile.ZipFile, opf_dir: str, manifest: dict) -> list[str]:
        """Chapter titles from the NCX (best effort); empty list if unavailable."""
        ncx_href = next((h for h in manifest.values() if h.lower().endswith(".ncx")), None)
        if not ncx_href:
            return []
        try:
            full = posixpath.normpath(posixpath.join(opf_dir, ncx_href))
            root = ET.fromstring(z.read(full))
        except Exception:  # noqa: BLE001
            return []
        ns = {"n": "http://www.daisy.org/z3986/2005/ncx/"}
        titles = []
        for nav in root.findall(".//n:navPoint/n:navLabel/n:text", ns):
            if nav.text and nav.text.strip():
                titles.append(nav.text.strip())
        return titles
