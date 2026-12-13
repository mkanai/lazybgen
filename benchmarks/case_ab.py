#!/usr/bin/env python3
"""Fresh-process A/B of single benchmark cases, to confirm or clear a suspect.

``ab_run.sh`` runs every case of a build in one process, in one order, so a
case of a few milliseconds is timed in whatever allocator state the cases
before it left, and that state differs between builds. A case can then read
slower on one build in every round without the build being slower.
``summarize_ab.py`` lists such cases; this script re-times each in a fresh
process per measurement, the builds alternating (ABBA), and reports the ratio
of the per-process medians with a bootstrap confidence interval.

    python benchmarks/case_ab.py --data-dir benchmarks/test_data \\
        --case 'region_scaling:50k x 10k region=50' --case 'ladder:500:single' \\
        base=/path/to/checkout-a new=/path/to/checkout-b

A case is ``<suite>:<case name>`` for ``compare_upscaled.py`` (the name as its
output and ``summarize_ab.py`` print it) or ``ladder:<samples>:<workload>`` for
the ``compare_libraries.py`` ladder. Only lazybgen is timed. Every build runs
the case definitions of this checkout's harness, so the builds read the same
case; each build is imported from its own directory (built in place), with its
own ``.venv/bin/python`` when there is one. Options after ``--`` go to
``compare_upscaled.py``'s parser, e.g. ``-- --dtype float32``.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys

HARNESS = os.path.dirname(os.path.abspath(__file__))

CHILD = r"""
import json, os, sys
build, harness, data_dir, spec, warmup, reps = sys.argv[1:7]
extra = sys.argv[7:]
# The build first: python -c puts the working directory ahead of everything.
sys.path[:0] = [build, harness]
import lazybgen
assert lazybgen.__file__.startswith(build + os.sep), (lazybgen.__file__, build)
import psutil
import compare_libraries as cl

suite, _, rest = spec.partition(":")
before, closers = None, []
if suite == "ladder":
    samples, workload = rest.split(":")
    variants = 10000
    bf, sf = cl.fixture_paths(data_dir, int(samples), variants)
    fn = cl.lazybgen_workloads(str(bf), str(sf), variants)[workload]
else:
    import compare_upscaled as cu
    p = cu.build_parser()
    args = p.parse_args(["--data-dir", data_dir, "--suite", suite] + extra)
    _, sizes = cu.resolve_args(p, args)
    # Build only the sizes the case name mentions, so a suite does not open or
    # read every fixture to rebuild one case.
    named = [s for s in sizes if rest.startswith(s[0] + " ")]
    cases = cu.SUITE_BUILDERS[suite](args, named or sizes)
    match = [c for c in cases if c["name"] == rest]
    for c in cases:
        if c not in match:
            cu._close_all(c)
    if not cases:
        raise SystemExit(f"suite {suite} has no fixtures in {data_dir}")
    if len(match) != 1:
        raise SystemExit(f"case {rest!r} not found in suite {suite}: {[c['name'] for c in cases]}")
    case = match[0]
    fn, before, closers = case["lazybgen"], case["before"], case["closers"]
r = cl.measure(fn, int(reps), int(warmup), psutil.Process(), before=before)
for c in closers or ():
    c()
if not r.get("ok"):
    raise SystemExit(r.get("error"))
print(json.dumps({"median": r["median_time"], "min": r["min_time"], "file": lazybgen.__file__}))
"""


def run_child(build, spec, args, extra):
    py = os.path.join(build, ".venv", "bin", "python")
    if not os.path.exists(py):
        py = sys.executable
    cmd = [py, "-c", CHILD, build, HARNESS, args.data_dir, spec, str(args.warmup), str(args.reps)] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, cwd="/")
    if p.returncode:
        raise SystemExit(f"{spec} on {build} failed:\n{p.stderr[-1500:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def bootstrap_ratio(a, b, iters=4000, seed=20261212):
    """95% interval of median(a) / median(b), resampling processes."""
    rng = random.Random(seed)
    stats = sorted(
        statistics.median(rng.choices(a, k=len(a))) / statistics.median(rng.choices(b, k=len(b))) for _ in range(iters)
    )
    return stats[int(0.025 * iters)], stats[int(0.975 * iters) - 1]


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("builds", nargs="+", help="name=path of a checkout built in place; the first is the reference")
    ap.add_argument("--data-dir", default="benchmarks/test_data")
    ap.add_argument("--case", action="append", required=True, help="<suite>:<name> or ladder:<samples>:<workload>")
    ap.add_argument("--procs", type=int, default=10, help="fresh processes per build per case")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5, help="timed calls per process; the process reports their median")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per child process")
    ap.add_argument("--output", default=None, help="write every per-process result here as JSON")
    args = ap.parse_args(argv)
    args.data_dir = os.path.abspath(args.data_dir)
    builds = []
    for item in args.builds:
        name, sep, path = item.partition("=")
        if not sep:
            ap.error(f"build {item!r} is not name=path")
        builds.append((name, os.path.abspath(path)))
    if len(builds) < 2:
        ap.error("give at least two builds")

    ref = builds[0][0]
    out = {"procs": args.procs, "reps": args.reps, "warmup": args.warmup, "builds": dict(builds), "cases": {}}
    print(f"| case | {' | '.join(n for n, _ in builds)} | {ref} / other (95% CI) |")
    print("|---|" + "---|" * len(builds) + "---|")
    for spec in args.case:
        res = {n: [] for n, _ in builds}
        for i in range(args.procs):
            for name, path in builds if i % 2 == 0 else builds[::-1]:
                res[name].append(run_child(path, spec, args, extra))
        meds = {n: [r["median"] for r in rs] for n, rs in res.items()}
        cells = [f"{statistics.median(meds[n]) * 1e3:.2f} ms" for n, _ in builds]
        ratios = []
        for name, _ in builds[1:]:
            lo, hi = bootstrap_ratio(meds[ref], meds[name])
            ratio = statistics.median(meds[ref]) / statistics.median(meds[name])
            ratios.append(f"{name} {ratio:.2f} ({lo:.2f}-{hi:.2f})")
        print(f"| {spec} | {' | '.join(cells)} | {'; '.join(ratios)} |", flush=True)
        out["cases"][spec] = res
        if args.output:
            with open(args.output, "w") as fh:
                json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
