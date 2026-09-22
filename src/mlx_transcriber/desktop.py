"""Start the desktop UI and explain a missing Tk install."""

from __future__ import annotations

import sys


def main() -> None:
    try:
        from .ui import main as run_ui
    except ModuleNotFoundError as exc:
        if exc.name != "tkinter":
            raise
        from .config import tk_requirement_message

        print(tk_requirement_message(), file=sys.stderr)
        raise SystemExit(1) from exc
    run_ui()


if __name__ == "__main__":
    main()
