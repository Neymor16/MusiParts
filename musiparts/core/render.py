"""Rendu de la partition (MusicXML -> SVG) avec Verovio, sans logiciel externe."""
from __future__ import annotations

from pathlib import Path


import threading

_LOCK = threading.Lock()


def _resource_dir() -> str:
    """Dossier des polices/ressources de Verovio, fixé explicitement (sinon le chemin
    compilé dans la bibliothèque peut être utilisé et les polices sont introuvables)."""
    import verovio
    return str(Path(verovio.__file__).resolve().parent / "data")


def musicxml_to_svgs(xml_path: Path, width: int = 2100, scale: int = 40) -> list[str]:
    with _LOCK:
        return _musicxml_to_svgs(xml_path, width, scale)


def _musicxml_to_svgs(xml_path: Path, width: int, scale: int) -> list[str]:
    import verovio

    res = _resource_dir()
    try:
        verovio.setDefaultResourcePath(res)
    except Exception:
        pass
    tk = verovio.toolkit(False)
    tk.setResourcePath(res)
    tk.setOptions({
        "pageWidth": width,
        "pageHeight": 2970,
        "scale": scale,
        "adjustPageHeight": False,
        "breaks": "auto",
        "footer": "none",
        "header": "auto",
    })
    # On lit le fichier nous-mêmes : sous Windows, Verovio n'ouvre pas les chemins avec accents
    # (ex. C:\Users\Hélène\…), ce qui faisait échouer toutes les partitions.
    data = Path(xml_path).read_text(encoding="utf-8")
    if not tk.loadData(data):
        raise RuntimeError("Verovio n'a pas pu lire la partition (MusicXML refusé).")
    return [qt_friendly(tk.renderToSVG(i)) for i in range(1, tk.getPageCount() + 1)]


def qt_friendly(svg: str) -> str:
    """Verovio imbrique un <svg> dans un autre ; Qt (SVG Tiny) l'ignore. On le remplace par un <g>."""
    import re

    outer = re.search(r'<svg[^>]*width="([\d.]+)px"[^>]*height="([\d.]+)px"', svg)
    inner = re.search(r'<svg class="definition-scale"([^>]*)viewBox="([\d.\-]+) ([\d.\-]+) ([\d.]+) ([\d.]+)"([^>]*)>', svg)
    if not outer or not inner:
        return svg
    W, H = float(outer.group(1)), float(outer.group(2))
    x, y, w, h = (float(inner.group(i)) for i in range(2, 6))
    g = (f'<g transform="scale({W / w:.6f} {H / h:.6f}) translate({-x} {-y})"'
         f'{inner.group(1)}{inner.group(6)}>')
    svg = svg[: inner.start()] + g + svg[inner.end():]
    svg = _flatten_tspans(svg)
    close = svg.rfind("</svg>")
    prev = svg.rfind("</svg>", 0, close)
    if prev != -1:
        svg = svg[:prev] + "</g>" + svg[prev + len("</svg>"):]
    return svg.replace(f'width="{outer.group(1)}px" height="{outer.group(2)}px"',
                       f'width="{outer.group(1)}px" height="{outer.group(2)}px" viewBox="0 0 {W:g} {H:g}"', 1)


_APP = None


def svgs_to_pdf(svgs: list[str], pdf_path: Path) -> Path:
    """Assemble les pages SVG en un PDF A4 (nécessite Qt, présent dans l'application)."""
    from PySide6.QtCore import QByteArray, QRectF
    from PySide6.QtGui import QPageSize, QPainter, QPdfWriter
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import QApplication

    global _APP
    if QApplication.instance() is None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _APP = QApplication([])  # doit vivre pendant le rendu
    writer = QPdfWriter(str(pdf_path))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setResolution(300)
    painter = QPainter(writer)
    try:
        for i, svg in enumerate(svgs):
            if i:
                writer.newPage()
            r = QSvgRenderer(QByteArray(svg.encode("utf-8")))
            vb = r.viewBoxF()
            page = QRectF(painter.viewport())
            k = min(page.width() / max(vb.width(), 1), page.height() / max(vb.height(), 1))
            r.render(painter, QRectF(0, 0, vb.width() * k, vb.height() * k))
    finally:
        painter.end()
    return pdf_path


def _flatten_tspans(svg: str) -> str:
    """Qt n'accepte pas les <tspan> imbriqués : on remonte les enfants d'un niveau."""
    import re

    pattern = re.compile(r"<tspan([^>]*)>\s*((?:<tspan[^>]*>[^<]*</tspan>\s*)+)</tspan>")
    def repl(m: "re.Match") -> str:
        parent_attrs = re.sub(r'\s(id|class)="[^"]*"', "", m.group(1))
        children = re.findall(r"<tspan([^>]*)>([^<]*)</tspan>", m.group(2))
        return "".join(f"<tspan{parent_attrs}{a}>{t}</tspan>" for a, t in children)
    prev = None
    while prev != svg:
        prev, svg = svg, pattern.sub(repl, svg)
    return svg
