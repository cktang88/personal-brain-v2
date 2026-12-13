"""Command line interface: ``brain <command>``. Run ``brain --help`` for the list.

Interviews run locally. Answers stay in memory unless you pass ``--save``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

PANELS = ("twin", "taste")


# --------------------------------------------------------------------------- interviews


def _portable(panel_name: str, neural: bool):
    from .data import load
    from .neural import Portable
    from .paths import result

    encoder = Portable.read(result(f"{panel_name}_{'encoder' if neural else 'linear'}.npz"))
    panel = load(panel_name)
    probes = panel.items.index.get_indexer(encoder.probes)
    target = panel.columns("test")
    return encoder, panel, probes, target, panel.semantics().iloc[target]


def _show(pred, prior, texts, top: int | None) -> None:
    pred, prior = np.asarray(pred), np.asarray(prior)
    order = np.argsort(-np.abs(pred - prior), kind="stable")
    for j in order[:top]:
        arrow = "↑" if pred[j] > prior[j] else "↓" if pred[j] < prior[j] else " "
        print(f"  {pred[j]:.2f} {arrow} (prior {prior[j]:.2f})  {texts[j]}")


def interview_portable(panel_name: str, neural: bool, top: int) -> int:
    from .prompt import QUIT, rating

    encoder, panel, probes, target, items = _portable(panel_name, neural)
    texts = panel.items.text.iloc[probes].tolist()
    print(f"{len(texts)} local questions. Nothing is saved. "
          "1 = strongly disagree, 5 = strongly agree.\n")
    answers = []
    for i, text in enumerate(texts, 1):
        value = rating(text, i, len(texts), allow_skip=True)
        if value == QUIT:
            return 1
        answers.append(np.nan if value is None else value)
    state = encoder.encode(answers)
    pred = encoder.predict(state, items)
    print(f"\n{len(state)} coordinates. Estimated ratings on a 1–5 scale, not verified beliefs.")
    _show(pred, items.prior.to_numpy(), panel.items.text.iloc[target].tolist(), top)
    return 0


def interview_session(panel_name: str, count: int, top: int, save: str | None,
                      resume: str | None) -> int:
    from .prompt import QUIT, rating
    from .session import Brain

    brain = Brain.load(resume) if resume else Brain(panel_name)
    print(f"Adaptive-order interview on {brain.name}. Up to {count} questions. "
          "1 = strongly disagree, 5 = strongly agree.\n")
    asked = 0
    while asked < count and (q := brain.next_question()) is not None:
        key, text = q
        asked += 1
        value = rating(text, asked, count)
        if value == QUIT:
            break
        if value is None:
            brain.skip(key)
        else:
            brain.observe(key, value)
    report = brain.report()
    answered, _ = brain.progress
    print(f"\nBased on {answered} answers. Estimated ratings on a 1–5 scale, not verified beliefs.")
    _show(report.prediction, report.prior, report.text.tolist(), top)
    if save:
        brain.save(save)
        print(f"\nInterview saved to {save}. Continue later with --resume {save}.")
    return 0


def interview_work(top: int | None) -> int:
    from .prompt import QUIT, rating
    from .relations import example

    model, questions, targets, prior, links = example()
    print("Work preferences. Local only, no downloads. "
          "1 = strongly disagree, 5 = strongly agree.\n")
    answers = np.full(len(model.prompts), np.nan)
    for i, key in enumerate(model.prompts):
        value = rating(questions[key], i + 1, len(model.prompts))
        if value == QUIT:
            break
        if value is not None:
            answers[i] = value
    prediction = model.predict(model.encode(answers), prior, links)
    print("\nPredicted self-ratings from 1 (untrue) to 5 (true). These are uncertain estimates.")
    _show(prediction, prior.to_numpy(), [targets[k] for k in prior.index], top)
    return 0


# --------------------------------------------------------------------------- commands


def cmd_interview(args) -> int:
    if args.panel == "work":
        return interview_work(args.top)
    if args.session or args.resume:
        return interview_session(args.panel, args.questions, args.top, args.save, args.resume)
    return interview_portable(args.panel, args.neural, args.top)


def cmd_replay(args) -> int:
    if args.panel == "work":
        from studies.reversals.links import replay

        replay()
        return 0
    encoder, panel, probes, target, items = _portable(args.panel, args.neural)
    people = panel.people("test")
    state = encoder.encode(panel.answers[np.ix_(people, probes)])
    pred = encoder.predict(state, items)
    truth = panel.answers[np.ix_(people, target)]
    model = "encoder" if args.neural else "linear"
    print(f"{args.panel} / {model}   {len(people)} people × {len(target)} targets")
    print(f"{len(probes)} probes → {state.shape[1]} coordinates. Errors averaged within person first.")
    for label, y in (("wording prior", items.prior.values), ("personalized", pred)):
        print(f"{label:<16} MSE {np.nanmean(np.nanmean((truth - y) ** 2, 1)):.5f}")
    return 0


def cmd_reproduce(args) -> int:
    from . import pipeline, verify

    steps = pipeline.select(args.steps, args.core)
    if args.list:
        for s in steps:
            print(f"{s.module:<42} {'core  ' if s.core else 'study '} {s.summary}")
        return 0
    done = pipeline.run(steps, keep_going=args.keep_going, quiet=args.quiet)
    failed = [s.module for s, code, _ in done if code]
    print(f"\n{len(done) - len(failed)}/{len(steps)} steps succeeded"
          f" in {sum(t for *_, t in done):.0f}s.")
    if failed:
        print("Failed: " + ", ".join(failed))
        return 1
    diffs = verify.check(rtol=args.rtol)
    _print_check(diffs, "HEAD")
    return 1 if diffs else 0


def _print_check(diffs, ref) -> None:
    if not diffs:
        print(f"All regenerated results match {ref} within tolerance.")
        return
    print(f"{len(diffs)} values differ from {ref}:")
    for d in diffs[:50]:
        print("  " + str(d))
    if len(diffs) > 50:
        print(f"  ... and {len(diffs) - 50} more")


def cmd_check(args) -> int:
    from .verify import check

    diffs = check(args.paths, ref=args.ref, rtol=args.rtol)
    _print_check(diffs, args.ref)
    return 1 if diffs else 0


def cmd_methods(args) -> int:
    from .model import methods

    for name, doc in methods().items():
        print(f"{name:<10} {doc}")
    return 0


# --------------------------------------------------------------------------- parser


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="brain", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    q = sub.add_parser("interview", help="answer a short interview and see your predictions")
    q.add_argument("--panel", choices=[*PANELS, "work"], default="work",
                   help="question set: work (offline, default), twin or taste (download once)")
    q.add_argument("--neural", action="store_true", help="use the small tanh encoder")
    q.add_argument("--session", action="store_true",
                   help="use the adaptive-order Brain session instead of the fixed 16 probes")
    q.add_argument("--questions", type=int, default=16, help="session length (default 16)")
    q.add_argument("--save", metavar="FILE", help="save session answers as JSON")
    q.add_argument("--resume", metavar="FILE", help="continue a saved session")
    q.add_argument("--top", type=int, default=8, help="predictions to show (default 8)")
    q.set_defaults(func=cmd_interview)

    r = sub.add_parser("replay", help="replay the fixed interview on held-out survey participants")
    r.add_argument("--panel", choices=[*PANELS, "work"], default="twin")
    r.add_argument("--neural", action="store_true", help="use the small tanh encoder")
    r.set_defaults(func=cmd_replay)

    x = sub.add_parser("reproduce", help="regenerate committed results, then check them")
    x.add_argument("steps", nargs="*", help="only steps whose module contains these strings")
    x.add_argument("--core", action="store_true", help="only the four main brain.* steps")
    x.add_argument("--list", action="store_true", help="list steps and exit")
    x.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    x.add_argument("--quiet", action="store_true", help="hide each step's own output")
    x.add_argument("--rtol", type=float, default=1e-9, help="relative tolerance (default 1e-9)")
    x.set_defaults(func=cmd_reproduce)

    c = sub.add_parser("check", help="compare result files with a git revision, numerically")
    c.add_argument("paths", nargs="*", help="files to compare (default: all changed results)")
    c.add_argument("--ref", default="HEAD", help="git revision (default HEAD)")
    c.add_argument("--rtol", type=float, default=1e-9, help="relative tolerance (default 1e-9)")
    c.set_defaults(func=cmd_check)

    m = sub.add_parser("methods", help="list the predictor families")
    m.set_defaults(func=cmd_methods)
    return p


def _legacy(argv: list[str]) -> list[str]:
    """Map the original ``python -m brain [--panel P] [--interview] [--neural]`` form."""
    if argv and not argv[0].startswith("-"):
        return argv
    if argv and argv[0] in ("-h", "--help"):
        return argv
    rest = [a for a in argv if a != "--interview"]
    if "--interview" in argv:
        if "--panel" not in rest:
            rest = ["--panel", "twin", *rest]
        return ["interview", *rest]
    return ["replay", *rest]


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(_legacy(sys.argv[1:] if argv is None else list(argv)))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
