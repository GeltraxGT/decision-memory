"""Command line interface for Decision Memory.

Subcommands (see CONTRACT.md):
    decisions ask "<question>" [--index data/index.json] [--top N]
    decisions timeline [--repo NAME] [--index data/index.json]
    decisions ingest --owner GeltraxGT --repos a,b,c --out data/corpus.json
    decisions build --corpus data/corpus.json --out data/index.json

Exit codes: 0 ok (including an honest no-record answer), 2 usage/input
error (bad arguments, missing or malformed index/corpus), 1 failure.

``ingest`` and ``build`` lazy-import ``decisions.ingest`` /
``decisions.extract`` inside the handler, so ``ask`` and ``timeline``
work standalone even when those modules are absent.
"""

import argparse
import importlib
import inspect
import json
import os
import sys

from .answer import answer_question, format_answer, format_timeline

__all__ = ["main", "build_parser"]

DEFAULT_INDEX = "data/index.json"
DEFAULT_CORPUS = "data/corpus.json"
ALLOWED_OWNER = "GeltraxGT"


class _InputError(Exception):
    """Usage/input problem: exit code 2."""


def build_parser():
    parser = argparse.ArgumentParser(
        prog="decisions",
        description=(
            "Decision Memory: extractive, cited answers over recorded "
            "project decisions (no LLM required)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    ask = subparsers.add_parser(
        "ask", help="ask why a decision was made"
    )
    ask.add_argument(
        "question",
        nargs="+",
        help="the question, e.g. \"why did we choose SQLite?\"",
    )
    ask.add_argument("--index", default=DEFAULT_INDEX,
                     help="path to index JSON (default: %(default)s)")
    ask.add_argument("--top", type=int, default=5,
                     help="maximum decisions to return (default: %(default)s)")

    timeline = subparsers.add_parser(
        "timeline", help="show decisions chronologically, grouped by month"
    )
    timeline.add_argument("--repo", default=None,
                          help="only show decisions for this repo")
    timeline.add_argument("--index", default=DEFAULT_INDEX,
                          help="path to index JSON (default: %(default)s)")

    ingest = subparsers.add_parser(
        "ingest", help="fetch the corpus from GitHub (GeltraxGT only)"
    )
    ingest.add_argument("--owner", default=ALLOWED_OWNER,
                        help="GitHub owner (default: %(default)s)")
    ingest.add_argument("--repos", required=True,
                        help="comma-separated repo names, e.g. a,b,c")
    ingest.add_argument("--out", default=DEFAULT_CORPUS,
                        help="corpus output path (default: %(default)s)")

    build = subparsers.add_parser(
        "build", help="extract decisions from a corpus into an index"
    )
    build.add_argument("--corpus", default=DEFAULT_CORPUS,
                       help="corpus input path (default: %(default)s)")
    build.add_argument("--out", default=DEFAULT_INDEX,
                       help="index output path (default: %(default)s)")
    return parser


def _load_index(path):
    if not os.path.isfile(path):
        raise _InputError(
            "index not found: %s\n"
            "Run `decisions ingest ...` and `decisions build ...` first, "
            "or pass --index PATH." % path
        )
    try:
        with open(path, "r", encoding="utf-8") as handle:
            index = json.load(handle)
    except OSError as exc:
        raise _InputError("cannot read index %s: %s" % (path, exc))
    except ValueError as exc:
        raise _InputError("index %s is not valid JSON: %s" % (path, exc))
    if isinstance(index, dict):
        if not isinstance(index.get("decisions"), list):
            raise _InputError(
                "index %s has no 'decisions' list; rebuild it with "
                "`decisions build`." % path
            )
    elif not isinstance(index, list):
        raise _InputError(
            "index %s must be a JSON object with a 'decisions' list." % path
        )
    return index


def _cmd_ask(args):
    question = " ".join(args.question).strip()
    if not question:
        raise _InputError("ask needs a non-empty question")
    if args.top < 1:
        raise _InputError("--top must be at least 1")
    index = _load_index(args.index)
    result = answer_question(index, question, top=args.top)
    sys.stdout.write(format_answer(result))
    return 0


def _cmd_timeline(args):
    index = _load_index(args.index)
    sys.stdout.write(format_timeline(index, repo=args.repo))
    return 0


# --- Lazy dispatch to Worker A's modules ---------------------------------
#
# The contract fixes the CLI surface but not the ingest/extract function
# signatures, so dispatch is deliberately tolerant: the first callable
# found among the conventional names is invoked with whichever of the
# known argument names it accepts (aliases included). A ``main(argv)``
# entry point receives a reconstructed argument list. If the callable
# returns corpus/index data instead of writing the output file itself,
# the CLI writes it as JSON.

_INGEST_ENTRY_POINTS = (
    "ingest",
    "run_ingest",
    "ingest_repos",
    "fetch_corpus",
    "build_corpus",
    "main",
)
_EXTRACT_ENTRY_POINTS = (
    "build_index",
    "build",
    "extract_decisions",
    "run_build",
    "main",
)

_ARG_ALIASES = {
    "owner": ("owner",),
    "repos": ("repos", "repo_list", "repositories", "repo_names"),
    "out": ("out", "out_path", "output", "output_path", "path"),
    "corpus": ("corpus", "corpus_path", "input", "input_path", "in_path"),
}


def _call_entry_point(module, names, values, argv_fallback, out_path):
    func = None
    func_name = None
    for name in names:
        candidate = getattr(module, name, None)
        if callable(candidate):
            func, func_name = candidate, name
            break
    if func is None:
        raise RuntimeError(
            "%s provides none of the expected entry points (%s)"
            % (module.__name__, ", ".join(names))
        )
    if func_name == "main":
        result = func(argv_fallback)
        return result if isinstance(result, int) else 0

    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in parameters.values()
    )
    kwargs = {}
    consumed_out = False
    for key, value in values.items():
        for alias in _ARG_ALIASES[key]:
            if accepts_kwargs or alias in parameters:
                kwargs[alias] = value
                if key == "out":
                    consumed_out = True
                break
    result = func(**kwargs)
    if isinstance(result, int):
        return result
    if result is not None and not consumed_out and out_path:
        directory = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(directory, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    return 0


def _lazy_module(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            "%s is not available (%s); ask/timeline still work, but this "
            "command needs the ingest/extract modules." % (module_name, exc)
        )


def _cmd_ingest(args):
    if args.owner != ALLOWED_OWNER:
        raise _InputError(
            "owner must be %s (Decision Memory indexes GeltraxGT repos "
            "only); got %r" % (ALLOWED_OWNER, args.owner)
        )
    repos = [name.strip() for name in args.repos.split(",") if name.strip()]
    if not repos:
        raise _InputError("--repos must name at least one repo")
    module = _lazy_module("decisions.ingest")
    return _call_entry_point(
        module,
        _INGEST_ENTRY_POINTS,
        {"owner": args.owner, "repos": repos, "out": args.out},
        ["--owner", args.owner, "--repos", ",".join(repos),
         "--out", args.out],
        args.out,
    )


def _cmd_build(args):
    if not os.path.isfile(args.corpus):
        raise _InputError(
            "corpus not found: %s\n"
            "Run `decisions ingest ...` first, or pass --corpus PATH."
            % args.corpus
        )
    module = _lazy_module("decisions.extract")
    return _call_entry_point(
        module,
        _EXTRACT_ENTRY_POINTS,
        {"corpus": args.corpus, "out": args.out},
        ["--corpus", args.corpus, "--out", args.out],
        args.out,
    )


_HANDLERS = {
    "ask": _cmd_ask,
    "timeline": _cmd_timeline,
    "ingest": _cmd_ingest,
    "build": _cmd_build,
}


def main(argv=None):
    """Run the CLI; returns the process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse already printed help / the usage error.
        return exc.code if isinstance(exc.code, int) else 2
    handler = _HANDLERS.get(getattr(args, "command", None))
    if handler is None:
        parser.print_usage(sys.stderr)
        print("decisions: error: a subcommand is required "
              "(ask, timeline, ingest, build)", file=sys.stderr)
        return 2
    try:
        return handler(args)
    except _InputError as exc:
        print("decisions: error: %s" % exc, file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print("decisions: error: %s" % exc, file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 1
    except Exception as exc:  # failure, not a usage problem
        print("decisions: failed: %s" % exc, file=sys.stderr)
        return 1
