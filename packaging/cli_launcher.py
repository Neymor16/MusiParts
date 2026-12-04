import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from musiparts.__main__ import _ensure_std_streams

    _ensure_std_streams()
    from musiparts.cli import main

    sys.exit(main(sys.argv[1:] or ["--help"]))
