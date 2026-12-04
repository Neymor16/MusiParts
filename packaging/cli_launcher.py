import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from musiparts.cli import main

    sys.exit(main(sys.argv[1:] or ["--help"]))
