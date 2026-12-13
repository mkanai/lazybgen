#!/usr/bin/env python3
"""Full-decode A/B of two or more lazybgen builds, one fresh process per measurement.

    python benchmarks/build_ab.py --build old=~/bench/base --build new=~/bench/new \\
        --file test_data/test_50000s_10000v_zlib_8bit.bgen \\
        --file test_data/test_100000s_2000v_zstd_8bit.bgen --threads 1,0

For a change below the library ladder's resolution, such as a vendored
libdeflate or zstd bump: each build is a checkout built in place, each process
imports one build and times ``load_bgen(nan_action="mean")`` (as
compare_libraries.py does) on one file, the minimum after a warm-up read, and
the build order rotates every rep so drift falls on all builds alike.
``--threads 0`` means the default thread count. Prints the median per build,
its range, and each build's median over the first build's.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
import lazybgen
assert lazybgen.__file__.startswith(sys.argv[1]), lazybgen.__file__
path, threads, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
kw = {} if threads == 0 else {"num_threads": threads}
ts = []
for _ in range(n):
    t = time.perf_counter()
    lazybgen.load_bgen(path, nan_action="mean", **kw)
    ts.append(time.perf_counter() - t)
print(min(ts[1:]))
"""


def python_for(build):
    venv = os.path.join(build, ".venv", "bin", "python")
    return venv if os.path.exists(venv) else sys.executable


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="append", required=True, help="NAME=PATH, a checkout built in place")
    ap.add_argument("--file", action="append", required=True, help="BGEN file to decode in full")
    ap.add_argument("--threads", default="1,0", help="comma-separated num_threads values; 0 = default")
    ap.add_argument("--reps", type=int, default=8, help="processes per build per config")
    ap.add_argument("--reads", type=int, default=3, help="reads per process; the first is a warm-up")
    ap.add_argument("--output", help="write all timings as JSON")
    a = ap.parse_args()
    if a.reads < 2:
        ap.error("--reads must be at least 2 (the first read is a warm-up)")
    builds = {}
    for spec in a.build:
        name, _, path = spec.partition("=")
        builds[name] = os.path.abspath(os.path.expanduser(path))
    names = list(builds)
    res = {}
    for path in a.file:
        for threads in (int(t) for t in a.threads.split(",")):
            label = f"{os.path.basename(path)} threads={'default' if threads == 0 else threads}"
            for rep in range(a.reps):
                # Rotation alone: with two builds, reversing odd reps as well
                # would cancel it and always run the same build first.
                k = rep % len(names)
                order = names[k:] + names[:k]
                for b in order:
                    p = subprocess.run(
                        [python_for(builds[b]), "-c", CHILD, builds[b], path, str(threads), str(a.reads)],
                        capture_output=True,
                        text=True,
                        env=dict(os.environ, PYTHONPATH=builds[b]),
                    )
                    if p.returncode:
                        sys.exit(f"{b} on {label} failed:\n{p.stderr[-800:]}")
                    res.setdefault(label, {}).setdefault(b, []).append(float(p.stdout))
            d = res[label]
            med = {b: statistics.median(v) for b, v in d.items()}
            parts = [f"{b} {med[b] * 1e3:.0f} ms [{min(d[b]) * 1e3:.0f}-{max(d[b]) * 1e3:.0f}]" for b in names]
            ratios = [f"{b}/{names[0]} {med[b] / med[names[0]]:.3f}" for b in names[1:]]
            print(f"{label}: " + ", ".join(parts) + " | " + ", ".join(ratios), flush=True)
    if a.output:
        with open(a.output, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
