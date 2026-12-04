import sys


def main() -> int:
    # Sans argument : interface graphique. Avec arguments : ligne de commande.
    if len(sys.argv) > 1:
        from musiparts.cli import main as cli_main
        return cli_main(sys.argv[1:])
    from musiparts.gui.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
