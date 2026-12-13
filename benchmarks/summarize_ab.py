#!/usr/bin/env python3
"""Tables for the README from an alternating two-build run (``ab_run.sh``).

Reads the result directory ``ab_run.sh`` writes and prints, as markdown:

1. the library ladder: lazybgen against the ``bgen`` package (speedup and
   lazybgen wall time) for one build, each cell the mean over rounds of that
   round's median of 3;
2. the build A/B on the same ladder: ``base / new`` time per cell, per round
   and averaged, with the ``bgen`` package's own round-to-round ratio as the
   drift control;
3. the upscaled suites: ``base / new`` per case, averaged over rounds;
4. peak RSS per build (``peak_memory.py``);
5. the interleaved remote reads (``compare_remote_builds.py``), medians of all
   reads over both passes;
6. suspects: local cases on which ``new`` was slower than ``base`` in every
   round by more than ``--suspect-margin``, with the ``case_ab.py`` command that
   re-times them in fresh processes. Every case of a round runs in one process
   in one order, so a short case can be slower in every round from the
   allocator state earlier cases leave behind, not from the build; a suspect
   is a regression only once ``case_ab.py`` agrees.

    python benchmarks/summarize_ab.py results/ --base base --new new
    python benchmarks/summarize_ab.py results/ --suspects-only   # one case spec per line
"""

import argparse
import glob
import json
import os
import re
import statistics


def load(path):
    with open(path) as fh:
        return json.load(fh)


def rounds(d, kind, build):
    files = sorted(glob.glob(os.path.join(d, f"{kind}_{build}_r*.json")))
    return [load(f) for f in files]


def fmt_t(s):
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 0.01:
        return f"{s * 1e3:.0f} ms"
    if s >= 0.001:
        return f"{s * 1e3:.1f} ms"
    return f"{s * 1e6:.0f} us"


def ladder_cells(runs):
    """{(samples, workload): {"lazybgen": [t per round], "bgen": [...]}}"""
    cells = {}
    for run in runs:
        for row in run["local"]:
            for w, m in row["workloads"].items():
                c = cells.setdefault((row["samples"], w), {"lazybgen": [], "bgen": [], "mb": row["file_size_mb"]})
                for lib in ("lazybgen", "bgen"):
                    if m[lib].get("ok"):
                        c[lib].append(m[lib]["median_time"])
    return cells


WORKLOADS = ("full_decode", "region", "scattered", "single")


def ladder_tables(d, build):
    cells = ladder_cells(rounds(d, "libs", build))
    samples = sorted({s for s, _ in cells})
    print(f"\n### Ladder, build `{build}`: speedup over bgen (bgen / lazybgen, mean of rounds)\n")
    print("| samples | " + " | ".join(WORKLOADS) + " |")
    print("|---|" + "---|" * len(WORKLOADS))
    for s in samples:
        out = []
        for w in WORKLOADS:
            c = cells.get((s, w))
            if not c or not c["lazybgen"] or not c["bgen"]:
                out.append("-")
                continue
            out.append(f"{statistics.mean(c['bgen']) / statistics.mean(c['lazybgen']):.1f}x")
        print(f"| {s} | " + " | ".join(out) + " |")
    print(f"\n### Ladder, build `{build}`: lazybgen wall time (mean of rounds)\n")
    print("| samples | " + " | ".join(WORKLOADS) + " |")
    print("|---|" + "---|" * len(WORKLOADS))
    for s in samples:
        out = []
        for w in WORKLOADS:
            c = cells.get((s, w))
            out.append(fmt_t(statistics.mean(c["lazybgen"])) if c and c["lazybgen"] else "-")
        print(f"| {s} | " + " | ".join(out) + " |")


def ladder_ab(d, base, new):
    b_runs, n_runs = rounds(d, "libs", base), rounds(d, "libs", new)
    bc, nc = ladder_cells(b_runs), ladder_cells(n_runs)
    print(f"\n### Ladder A/B: `{base}` time / `{new}` time (>1: `{new}` faster)\n")
    print("Per round, then the ratio of the round means.\n")
    print("bgen column: the bgen package measured in the `base` run over the `new` run, i.e. machine drift.\n")
    print("| samples | workload | lazybgen per round | lazybgen mean | bgen (drift) |")
    print("|---|---|---|---|---|")
    for key in sorted(bc):
        if key not in nc:
            continue
        b, n = bc[key], nc[key]
        if not b["lazybgen"] or not n["lazybgen"]:
            continue
        per = [f"{x / y:.2f}" for x, y in zip(b["lazybgen"], n["lazybgen"])]
        mean = statistics.mean(b["lazybgen"]) / statistics.mean(n["lazybgen"])
        drift = statistics.mean(b["bgen"]) / statistics.mean(n["bgen"]) if b["bgen"] and n["bgen"] else float("nan")
        print(f"| {key[0]} | {key[1]} | {' / '.join(per)} | **{mean:.2f}** | {drift:.2f} |")


def upscaled_rounds(d, build):
    """{(suite, case name): [lazybgen median per round]}"""
    acc = {}
    for run in rounds(d, "upscaled", build):
        for suite, cases in run.get("suites", {}).items():
            for case in cases or []:
                lz = (case.get("results") or {}).get("lazybgen") or {}
                if lz.get("ok") and lz.get("median_time"):
                    acc.setdefault((suite, case["name"]), []).append(lz["median_time"])
    return acc


def upscaled_ab(d, base, new):
    b, n = upscaled_rounds(d, base), upscaled_rounds(d, new)
    if not b or not n:
        return
    print(f"\n### Upscaled suites A/B: `{base}` / `{new}` (lazybgen, mean of rounds)\n")
    print(f"| suite | case | {base} | {new} | ratio |")
    print("|---|---|---|---|---|")
    for key in b:
        if key in n:
            bt, nt = statistics.mean(b[key]), statistics.mean(n[key])
            print(f"| {key[0]} | {key[1]} | {fmt_t(bt)} | {fmt_t(nt)} | {bt / nt:.2f} |")


def suspects(d, base, new, margin):
    """Case specs (as ``case_ab.py`` takes them) slower on ``new`` in every round.

    Ladder cells are judged on the lazybgen ratio over the ``bgen`` package's
    ratio in the same round pair, so machine drift does not raise a suspect.
    """
    found = []
    bc, nc = ladder_cells(rounds(d, "libs", base)), ladder_cells(rounds(d, "libs", new))
    for key in sorted(bc):
        b, n = bc[key], nc.get(key)
        if not n or not b["lazybgen"] or len(b["lazybgen"]) != len(n["lazybgen"]):
            continue
        per = []
        for i, (x, y) in enumerate(zip(b["lazybgen"], n["lazybgen"])):
            drift = b["bgen"][i] / n["bgen"][i] if i < len(b["bgen"]) and i < len(n["bgen"]) else 1.0
            per.append(x / y / drift)
        if per and all(r < 1 - margin for r in per):
            found.append((f"ladder:{key[0]}:{key[1]}", per))
    ub, un = upscaled_rounds(d, base), upscaled_rounds(d, new)
    for key, bt in ub.items():
        nt = un.get(key)
        if not nt or len(nt) != len(bt):
            continue
        per = [x / y for x, y in zip(bt, nt)]
        if all(r < 1 - margin for r in per):
            found.append((f"{key[0]}:{key[1]}", per))
    return found


def print_suspects(found, margin):
    print(f"\n### Suspects: slower on `new` in every round by more than {margin:.0%}\n")
    if not found:
        print("None.")
        return
    for spec, per in found:
        print(f"- `{spec}`: " + " / ".join(f"{r:.2f}" for r in per))
    cases = " ".join(f"--case '{spec}'" for spec, _ in found)
    print(
        "\nA suspect is a regression only once fresh processes agree; re-time them with\n\n"
        f"    python benchmarks/case_ab.py --data-dir DATA {cases} base=BASE new=NEW"
    )


def peak(d, base, new):
    paths = {b: os.path.join(d, f"peak_{b}.json") for b in (base, new)}
    if not all(os.path.exists(p) for p in paths.values()):
        return
    data = {b: load(p) for b, p in paths.items()}
    print("\n### Peak RSS, MiB (median): lazybgen base / lazybgen new / bgen\n")
    print("| samples | workload | base | new | bgen |")
    print("|---|---|---|---|---|")
    keys = sorted({k.rsplit("|", 1)[0] for k in data[new]}, key=lambda k: (int(k.split("|")[0]), k))
    for k in keys:
        s, w = k.split("|")
        b = data[base].get(f"{k}|lazybgen")
        n = data[new].get(f"{k}|lazybgen")
        g = data[new].get(f"{k}|bgen")
        cell = lambda v: f"{statistics.median(v):.0f}" if v else "-"  # noqa: E731
        print(f"| {s} | {w} | {cell(b)} | {cell(n)} | {cell(g)} |")


def remote(d, base, new):
    files = sorted(glob.glob(os.path.join(d, "remote_p*.json")))
    if not files:
        return
    acc = {}
    for f in files:
        for label, wl in load(f)["results"].items():
            for w, row in wl.items():
                for build, cell in row.items():
                    if cell.get("ok"):
                        acc.setdefault((label, w, build), []).extend(cell["times"])
    print(f"\n### Remote, interleaved: median of all reads over {len(files)} passes\n")
    print(f"| fixture | workload | {base} | {new} | {base}/{new} |")
    print("|---|---|---|---|---|")
    for label, w in sorted({(k[0], k[1]) for k in acc}):
        b, n = acc.get((label, w, base)), acc.get((label, w, new))
        if b and n:
            bm, nm = statistics.median(b), statistics.median(n)
            print(f"| {label} | {w} | {fmt_t(bm)} (n={len(b)}) | {fmt_t(nm)} (n={len(n)}) | {bm / nm:.2f} |")


def download(d):
    path = os.path.join(d, "download.log")
    if not os.path.exists(path):
        return
    secs, size = [], None
    for line in open(path):
        m = re.match(r"download \d+ ([\d.]+) s (\d+) bytes", line)
        if m:
            secs.append(float(m.group(1)))
            size = int(m.group(2))
    if secs:
        med = statistics.median(secs)
        gib = size / 2**30
        print(f"\nWhole-file download: median {med:.2f} s of {len(secs)} ({gib:.2f} GiB, {gib / med:.2f} GiB/s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results")
    ap.add_argument("--base", default="base")
    ap.add_argument("--new", default="new")
    ap.add_argument("--suspect-margin", type=float, default=0.05, help="slowdown in every round that makes a suspect")
    ap.add_argument("--suspects-only", action="store_true", help="print only the suspect case specs, one per line")
    a = ap.parse_args()
    found = suspects(a.results, a.base, a.new, a.suspect_margin)
    if a.suspects_only:
        for spec, _ in found:
            print(spec)
        return
    ladder_tables(a.results, a.new)
    ladder_ab(a.results, a.base, a.new)
    upscaled_ab(a.results, a.base, a.new)
    peak(a.results, a.base, a.new)
    remote(a.results, a.base, a.new)
    download(a.results)
    print_suspects(found, a.suspect_margin)


if __name__ == "__main__":
    main()
