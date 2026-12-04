import sys


def _ensure_std_streams() -> None:
    """Sous Windows, l'application sans console a sys.stdout/sys.stderr = None.
    Plusieurs bibliothèques (tqdm, yt-dlp, torch…) y écrivent quand même : on les redirige
    vers un fichier journal, utile aussi pour diagnostiquer un problème."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    import os
    import tempfile
    try:
        from musiparts.paths import app_data_dir

        log_dir = app_data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "musiparts.log"
        if path.exists() and path.stat().st_size > 5_000_000:
            path.replace(log_dir / "musiparts.old.log")
        stream = open(path, "a", encoding="utf-8", errors="replace", buffering=1)
    except Exception:  # noqa: BLE001
        stream = open(os.path.join(tempfile.gettempdir(), "musiparts.log"), "a", encoding="utf-8",
                      errors="replace", buffering=1)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    if getattr(sys, "__stdout__", None) is None:
        sys.__stdout__ = stream
    if getattr(sys, "__stderr__", None) is None:
        sys.__stderr__ = stream


def main() -> int:
    _ensure_std_streams()
    # Sans argument : interface graphique. Avec arguments : ligne de commande.
    if len(sys.argv) > 1:
        from musiparts.cli import main as cli_main
        return cli_main(sys.argv[1:])
    from musiparts.gui.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
