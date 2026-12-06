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
    return musicxml_render(xml_path, width, scale)[0]


def musicxml_render(xml_path: Path, width: int = 2100, scale: int = 40) -> tuple[list[str], list[tuple]]:
    """Pages SVG + repères de lecture : [(position en noires, page, x, haut, bas)], coordonnées en
    fraction de la page (0..1). Sert à la ligne rouge qui suit la lecture."""
    with _LOCK:
        return _musicxml_to_svgs(xml_path, width, scale)


def _musicxml_to_svgs(xml_path: Path, width: int, scale: int) -> tuple[list[str], list[tuple]]:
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
    raw = [tk.renderToSVG(i) for i in range(1, tk.getPageCount() + 1)]
    try:
        cursor = cursor_map(tk.renderToTimemap(), raw)
    except Exception:  # noqa: BLE001  (la ligne de lecture est un plus : jamais bloquant)
        cursor = []
    return [qt_friendly(x) for x in raw], cursor


def _note_positions(svg: str) -> tuple[dict[str, tuple[float, float]], list[tuple[float, float, float, float]], tuple]:
    """Position (x, y) de chaque note, portées (x0, x1, haut, bas) et viewBox interne d'une page Verovio."""
    import re

    vb = re.search(r'<svg class="definition-scale"[^>]*viewBox="([\d.\-]+) ([\d.\-]+) ([\d.]+) ([\d.]+)"', svg)
    box = tuple(float(vb.group(i)) for i in range(1, 5)) if vb else None
    mg = re.search(r'class="page-margin" transform="translate\(([\d.\-]+),\s*([\d.\-]+)\)"', svg)
    if box and mg:          # les coordonnées des notes sont relatives à la marge de la page
        box = (box[0] - float(mg.group(1)), box[1] - float(mg.group(2)), box[2], box[3])
    notes = {}
    for m in re.finditer(r'<g id="([^"]+)" class="note[^"]*">\s*<g class="notehead">\s*<use[^>]*translate\(([\d.\-]+),\s*([\d.\-]+)\)', svg):
        notes[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    staves = []
    for m in re.finditer(r'class="staff">((?:\s*<path d="M[\d.\-]+ [\d.\-]+ L[\d.\-]+ [\d.\-]+"[^>]*/>){5})', svg):
        lines = [tuple(map(float, l)) for l in re.findall(r'M([\d.\-]+) ([\d.\-]+) L([\d.\-]+) [\d.\-]+', m.group(1))]
        ys = [l[1] for l in lines]
        staves.append((lines[0][0], lines[0][2], min(ys), max(ys)))
    return notes, staves, box


def cursor_map(timemap: list[dict], pages: list[str]) -> list[tuple]:
    where: dict[str, tuple] = {}
    for pi, svg in enumerate(pages):
        notes, staves, box = _note_positions(svg)
        if not box or not staves:
            continue
        vx, vy, vw, vh = box
        for nid, (x, y) in notes.items():
            st = min(staves, key=lambda s: 0 if s[2] - 400 <= y <= s[3] + 400 else min(abs(y - s[2]), abs(y - s[3])))
            # une ligne par système : si plusieurs portées se suivent (piano), on couvre les deux
            top, bot = st[2], st[3]
            for o in staves:
                if abs(o[0] - st[0]) < 5 and abs(o[2] - st[3]) < 1200 and o[2] > st[3]:
                    bot = max(bot, o[3])
                if abs(o[0] - st[0]) < 5 and abs(st[2] - o[3]) < 1200 and o[3] < st[2]:
                    top = min(top, o[2])
            pad = (st[3] - st[2]) * 0.6
            where[nid] = (pi, (x - vx) / vw, (top - pad - vy) / vh, (bot + pad - vy) / vh)
    out = []
    for ev in timemap:
        for nid in ev.get("on", []) or []:
            if nid in where:
                out.append((float(ev.get("qstamp", 0.0)),) + where[nid])
                break
    out.sort(key=lambda r: r[0])
    return out


def cursor_at(cursor: list[tuple], q: float) -> tuple[int, float, float, float] | None:
    """(page, x, haut, bas) de la ligne de lecture pour la position q (en noires)."""
    if not cursor:
        return None
    import bisect

    qs = [c[0] for c in cursor]
    i = bisect.bisect_right(qs, q) - 1
    if i < 0:
        c = cursor[0]
        return c[1], c[2], c[3], c[4]
    c = cursor[i]
    x = c[2]
    if i + 1 < len(cursor):
        n = cursor[i + 1]
        same_line = n[1] == c[1] and abs(n[3] - c[3]) < 1e-3 and n[2] > c[2]
        if same_line and n[0] > c[0]:
            x = c[2] + (n[2] - c[2]) * (q - c[0]) / (n[0] - c[0])
        elif n[0] > c[0]:          # fin de ligne : on avance un peu jusqu'au bout de la mesure
            x = c[2] + min(0.04, 0.02 * (q - c[0]))
    return c[1], x, c[3], c[4]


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
