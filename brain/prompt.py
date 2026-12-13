"""Terminal prompts for local interviews. Nothing typed here is saved or sent anywhere."""

from __future__ import annotations

QUIT = "quit"
SKIP = None


def rating(text: str, number: int | None = None, total: int | None = None,
           allow_skip: bool = True, read=input) -> int | str | None:
    """Ask for a 1–5 rating.

    Returns the rating, ``None`` if the question was skipped (Enter), or
    :data:`QUIT` on ``q``, end of input or Ctrl-C.
    """
    head = f"[{number}/{total}] " if number is not None and total is not None else ""
    hint = "1-5, Enter to skip, q to quit" if allow_skip else "1-5, q to quit"
    valid = {"1", "2", "3", "4", "5", "q"} | ({""} if allow_skip else set())
    try:
        answer = read(f"{head}{text}\n  [{hint}] > ").strip().lower()
        while answer not in valid:
            answer = read(f"  Please enter {hint} > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return QUIT
    if answer == "q":
        return QUIT
    return int(answer) if answer else SKIP
