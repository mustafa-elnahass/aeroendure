# -*- coding: utf-8 -*-
"""Batch CLI for the paper reproduction package.

Usage:
    python -m aeroendure.repro list
    python -m aeroendure.repro run <experiment> [--preset quick|default|paper]
                                              [--out DIR] [--json '{"k": v}']
    python -m aeroendure.repro run paper_p1 [--preset quick] [--out DIR]   # whole paper
    python -m aeroendure.repro run all [--preset quick] [--out DIR]        # everything

Results are written to --out (default: ./repro_results) as JSON, CSV and PNG.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from aeroendure.repro.catalog import CATALOG, experiments


def _parse_overrides(text):
    return json.loads(text) if text else {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aeroendure.repro", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("list", "run"), help="list experiments or run them")
    ap.add_argument("target", nargs="?", default=None,
                    help="experiment key (p1_shear_table), module (paper_p1) or 'all'")
    ap.add_argument("--preset", default="default", choices=("quick", "default", "paper"),
                    help="parameter preset (default: default)")
    ap.add_argument("--out", default="repro_results", help="output directory")
    ap.add_argument("--json", default=None, help='extra kwargs, e.g. \'{"runs": 2}\'')
    args = ap.parse_args(argv)

    if args.command == "list":
        for mod, exps in experiments().items():
            print("%s:" % mod)
            for e in exps:
                print("  %-22s %s" % (e["key"], e["label"]))
        return 0

    if not args.target:
        ap.error("run needs an experiment key, a module name or 'all'")
    overrides = _parse_overrides(args.json)
    if args.target == "all":
        keys = [c[1] for c in CATALOG]
    elif args.target.startswith("paper_p"):
        keys = [c[1] for c in CATALOG if c[0] == args.target]
    else:
        keys = [args.target]
    os.makedirs(args.out, exist_ok=True)
    from aeroendure.repro.catalog import run_experiment
    failures = 0
    t0 = time.time()
    for i, key in enumerate(keys, 1):
        print("[%d/%d] %s (%s) ..." % (i, len(keys), key, args.preset), flush=True)
        try:
            res, entry = run_experiment(key, args.preset, **dict(overrides))
        except Exception as exc:                      # noqa: BLE001 - report and continue
            failures += 1
            print("    FAILED: %s: %s" % (type(exc).__name__, exc))
            continue
        files = res.save_all(args.out)
        print("    %s | saved %d files" % (res.summary().splitlines()[0], len(files["json"] + files["csv"] + files["figures"])))
    print("done in %.1f s, %d failure(s); results in %s" % (time.time() - t0, failures, args.out))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
