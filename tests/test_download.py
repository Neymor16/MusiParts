"""Téléchargeur de modèles : reprise, coupures, serveur sans plages, annulation."""
import http.server
import os
import threading

import pytest

from musiparts.core import download as D

DATA = os.urandom(3 * (1 << 20) + 12345)


class Handler(http.server.BaseHTTPRequestHandler):
    ranges = True
    fail_every = 0          # coupe la connexion après N octets envoyés
    slow = 0.0              # pause entre deux paquets de 64 Ko
    calls = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        type(self).calls += 1
        start, end = 0, len(DATA) - 1
        rng = self.headers.get("Range")
        if rng and self.ranges:
            a, b = rng.split("=")[1].split("-")
            start, end = int(a), int(b) if b else len(DATA) - 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(DATA)}")
        else:
            self.send_response(200)
        body = DATA[start:end + 1]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        limit = self.fail_every or len(body)
        try:
            if self.slow:
                import time
                for i in range(0, limit, 65536):
                    self.wfile.write(body[i:min(limit, i + 65536)])
                    time.sleep(self.slow)
            else:
                self.wfile.write(body[:limit])
        except OSError:
            pass
        if limit < len(body):
            self.close_connection = True


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(D, "MIN_PARALLEL", 1 << 20)
    monkeypatch.setattr(D, "RETRY_PAUSE", 0.0)
    D.CANCEL.clear()

    def make(**kw):
        h = type("H", (Handler,), dict(kw, calls=0))
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        make.servers.append(srv)
        return f"http://127.0.0.1:{srv.server_port}/model.ckpt", h
    make.servers = []
    yield make
    for s in make.servers:
        s.shutdown()


def test_parallel_download_with_progress(server, tmp_path):
    url, h = server()
    seen = []
    out = D.download(url, tmp_path / "m.ckpt", lambda d, t, s: seen.append((d, t)))
    assert out.read_bytes() == DATA
    assert seen[-1] == (len(DATA), len(DATA))
    assert not list(tmp_path.glob("*.part*"))


def test_resumes_after_cuts(server, tmp_path):
    url, h = server(fail_every=200_000)       # chaque connexion est coupée en cours de route
    out = D.download(url, tmp_path / "m.ckpt")
    assert out.read_bytes() == DATA
    assert h.calls > 10


def test_server_without_ranges(server, tmp_path):
    url, h = server(ranges=False)
    assert D.download(url, tmp_path / "m.ckpt").read_bytes() == DATA


def test_cancel_keeps_parts_and_resume(server, tmp_path):
    url, h = server(slow=0.1)
    dest = tmp_path / "m.ckpt"

    def cb(done, total, speed):
        if done > len(DATA) // 3:
            D.CANCEL.set()
    with pytest.raises(D.Cancelled):
        D.download(url, dest, cb)
    assert not dest.exists()
    kept = sum(p.stat().st_size for p in tmp_path.glob("*.part*"))
    assert kept > 0
    D.CANCEL.clear()
    assert D.download(url, dest).read_bytes() == DATA


def test_fmt_progress():
    msg = D.fmt_progress("BS-RoFormer", 300 << 20, 610 << 20, 4.2 * (1 << 20))
    assert "300 / 610 Mo" in msg and "4,2 Mo/s" in msg and "reste 1 min" in msg
