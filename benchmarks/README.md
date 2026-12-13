# lazybgen benchmarks

How lazybgen's published numbers are measured, the numbers for 0.5.0, and how they compare with earlier releases.

Unless stated otherwise, every number here comes from a 16 vCPU / 125 GB n2-highmem-16 GCE VM (Xeon 2.80 GHz) reading synthetic zlib / 8-bit fixtures from `generate_test_bgen.py`, with the page cache warm. The 0.5.0 numbers were measured on a pre-release build that differs from 0.5.0 only by correctness fixes outside the decode loops. Local times are the median of 3 runs after a warmup, averaged over two rounds that alternate the two builds being compared; remote times are medians of 10 reads interleaved between builds, each in a fresh process with the `.bgi` already cached. Scattered reads take every tenth variant of the file. Absolute times differ between hosts of one machine type by up to 18%, so compare builds only within one run.

## Tools

| Script | What it does |
|---|---|
| `bench_vm.sh` | Runs a release comparison end to end on a temporary GCE VM: creates it, builds two git refs (shipped as a bundle, so unpushed commits work), fetches the fixtures, runs `ab_run.sh`, copies the results back and deletes the VM. Project, zone, fixture bucket and accounts are arguments. `vm_setup.sh` is its VM side |
| `ab_run.sh` | The release A/B behind the tables below (all but the transport comparison): two builds, alternating round by round, through `compare_libraries.py`, `compare_upscaled.py`, `peak_memory.py`, `readme_figures.py`, interleaved remote reads (`compare_remote_builds.py`) and a whole-file download baseline |
| `summarize_ab.py` | Turns an `ab_run.sh` result directory into the tables below, ending with the suspects: cases slower on the new build in every round by more than 5% |
| `case_ab.py` | Re-times named cases in a fresh process per measurement, the builds alternating, with a bootstrap 95% interval. A suspect is a regression only once this agrees, since a short case timed inside a long run depends on the allocator state earlier cases left |
| `compare_libraries.py` | lazybgen against the `bgen` package across the sample-count ladder (local), plus lazybgen-only remote reads |
| `peak_memory.py` | Peak RSS of each `compare_libraries.py` read, each in a fresh process (Linux, `VmHWM`) |
| `compare_upscaled.py` | The workloads the ladder holds constant: region width, cohorts, streaming, encodings, index size, point-query loops, thread count |
| `compare_remote_builds.py` | Remote reads of several builds or transports, interleaved read by read |
| `compare_remote_backends.py` | obstore against fsspec on one `gs://` or `s3://` URL, checking that both return identical dosages |
| `build_ab.py` | Full decodes of two or more builds in fresh processes, for differences of a few percent such as a vendored library bump |
| `readme_figures.py` | The smaller figures quoted in the README (point-query loops, `float32`, thread count) |
| `generate_test_bgen.py` | Regenerates the fixtures: `--mode ladder` for the ladder, `--mode upscale` for the upscaled suites (needs the `bgen` writer and `bgenix`) |
| `run_benchmark.py`, `compare_results.py`, `benchmark_commits.sh`, `Dockerfile.benchmark`, `analyze_profiles.py`, `run_remote_benchmark.py` | The older per-commit development harness: in-process timing over a configuration matrix, a Docker build of any commit, cross-run comparison with regression flags, cProfile/perf profiling, and remote read amplification. Not used for the published tables |

A release comparison needs the fixtures in a `gs://` prefix with a checksum manifest beside them, then runs from the repository root:

```bash
python benchmarks/generate_test_bgen.py --mode ladder
python benchmarks/generate_test_bgen.py --mode upscale
(cd benchmarks/test_data && md5sum *.bgen *.bgi *.sample > MANIFEST.md5)   # GNU md5sum format (gmd5sum on macOS)
gcloud storage cp benchmarks/test_data/* gs://BUCKET/PREFIX/

benchmarks/bench_vm.sh --project PROJECT --zone ZONE --fixtures gs://BUCKET/PREFIX \
    --base v0.4.0 --new my-branch --out bench-results
python benchmarks/summarize_ab.py bench-results
```

It takes about 3 hours. Pick the zone of the fixture bucket so remote reads are same-region.

## Local: lazybgen against the `bgen` package

[`bgen`](https://pypi.org/project/bgen/) (1.9.0) is the other actively maintained random-access BGEN reader on PyPI. Each library is driven through its own idiomatic API, and both produce the same number of float64 dosages (lazybgen as samples x variants, `bgen` as variants x samples):

| Workload      | lazybgen                              | bgen                                          |
|---------------|---------------------------------------|-----------------------------------------------|
| `full_decode` | `load_bgen(path)`                     | iterate all variants, stack `alt_dosage`      |
| `region`      | `load_bgen(region="chr:start-end")`   | `fetch(chrom, start, stop)` + `alt_dosage`    |
| `scattered`   | `load_bgen(variant_filter=...)`       | `at_position(pos)` loop (1000 variants)       |
| `single`      | `load_bgen(region=)` (one variant)    | `at_position(pos)` (one variant)              |

lazybgen uses its default parallel decode (one worker per CPU); `bgen` decodes one variant at a time. The harness needs `bgen`, `psutil` and, to generate fixtures, `bgenix`; `peak_memory.py` needs Linux. Reproduce with:

```bash
python benchmarks/generate_test_bgen.py --mode ladder   # 500 to 500k samples x 10k variants, ~12 GB
python benchmarks/compare_libraries.py --data-dir benchmarks/test_data \
    --output compare_results.json --max-full-gb 64
python benchmarks/peak_memory.py --data-dir benchmarks/test_data
```

Speedup over `bgen` (bgen time / lazybgen time), 0.5.0, measured 2026-12-12:

| samples (x 10k var) | file    | full_decode | region (2000 var) | scattered (1000 var) | single |
|---------------------|---------|-------------|--------|-----------|--------|
| 500                 | 11 MiB  | 7.8x | 5.6x | 4.7x | 0.7x |
| 1k                  | 20 MiB  | 14.1x | 10.0x | 6.3x | 0.9x |
| 5k                  | 94 MiB  | 22.5x | 15.8x | 8.8x | 2.6x |
| 10k                 | 187 MiB | 25.5x | 20.5x | 12.3x | 3.9x |
| 50k                 | 931 MiB | 25.9x | 25.0x | 21.0x | 10.4x |
| 100k                | 1.8 GiB | 25.3x | 24.7x | 22.5x | 13.3x |
| 500k                | 9.1 GiB | 25.8x | 25.4x | 25.2x | 17.9x |

lazybgen wall time:

| samples | full_decode | region | scattered | single |
|---------|-------------|--------|-----------|--------|
| 500     | 20 ms | 5.9 ms | 6.1 ms | 985 us |
| 1k      | 20 ms | 6.0 ms | 6.5 ms | 1.1 ms |
| 5k      | 38 ms | 12 ms | 12 ms | 1.1 ms |
| 10k     | 71 ms | 17 ms | 15 ms | 1.3 ms |
| 50k     | 314 ms | 66 ms | 41 ms | 2.0 ms |
| 100k    | 618 ms | 128 ms | 72 ms | 3.1 ms |
| 500k    | 3.08 s | 633 ms | 326 ms | 11 ms |

The lead grows with sample count, as the parallel decode gets more to work on and fixed per-read costs stop mattering. Rows below 10k samples are a few milliseconds end to end, so treat them as noisier. Two caveats:

- **`single` depends on what the process has already read.** The ladder runs all workloads for a size in one process, so `single` finds the `.sample` file parsed and cached. In a fresh process, opening the 500k-sample file and reading one variant takes 203 ms with lazybgen (given the `.sample` file) and 218 ms with `bgen` (median of 5), most of it parsing 500k sample IDs.
- **A loop of point queries pays a fixed cost per call**, including a one-row variant-info DataFrame. For 500 lookups at 5k samples with a `.sample` file (fastest of 3 warm passes), one call per position costs 298 us each on an open reader and 781 us through `load_bgen`; the same positions as one `variant_filter` cost 11.3 us each.

**Peak memory.** A local file is memory-mapped and read in place, so a read costs about the matrix it returns. Peak RSS in MiB, lazybgen / `bgen`, each read in a fresh process (median of 3):

| samples | full_decode | region | scattered |
|---------|-------------|--------|-----------|
| 5k   | 559 / 421 | 175 / 116 | 202 / 78 |
| 50k  | 4834 / 3858 | 1034 / 806 | 670 / 425 |
| 100k | 9583 / 7676 | 1989 / 1572 | 1150 / 810 |
| 500k | 47551 / 38225 | 9610 / 7707 | 4973 / 3892 |

lazybgen peaks about a quarter above its output and `bgen` barely above it; the ratio is larger at small sample counts, where fixed overhead dominates. `full_decode` materializes the whole matrix (37 GiB at 500k x 10k); on a smaller host read a region or stream with `iter_variants`.

## Remote (`gs://`)

`bgen` has no remote path, so the comparison is against downloading the whole file first. lazybgen fetches only the requested variants, so its time depends on the sample count and on how many variants are requested and how they are spread, not on the file size.

**Remote comparisons must be interleaved.** A link drifts far more over minutes than the effects being measured (one read has ranged from 24 s to 180 s across a day on one machine), so `compare_remote_builds.py` alternates every configuration read by read.

**Against downloading first.** The baseline is a whole-file `gcloud storage cp` (9.1 GiB in 6.59 s, 1.38 GiB/s same-region, median of 5) plus the same read from the local copy with lazybgen (11 ms, 0.63 s and 0.33 s, from the ladder above). The 45 and 91 GiB columns scale the download by size and assume the same lazybgen time on a larger file of the same layout. 0.5.0, 500k samples, 2026-12-12:

| Read (500k samples)       | lazybgen `gs://` | 10k var (9.1 GiB) | 50k var (45 GiB) | 100k var (91 GiB) |
|---------------------------|------------------|------------------|-----------------|------------------|
| One variant               | 0.30 s           | ~22x             | ~110x           | ~220x            |
| Region (2000 contiguous)  | 1.53 s           | 4.7x             | ~22x            | ~44x             |
| Scattered (1000 variants) | 1.15 s           | 6.0x             | ~29x            | ~58x             |

The region read is the closest case: at 10k variants a 2000-variant region is a fifth of the file. 0.5.0 streams it at about 1.2 GiB/s, near the download's own rate; 0.4.0 took 6.3 s for it in the same run, 1.1x ahead of downloading first. The download rate itself varies from day to day (0.84 to 1.73 GiB/s on this VM type), and a same-region link is its best case, so a laptop, cross-region or metered link widens every gap. Reading the downloaded copy with `bgen` instead would widen them further.

### obstore against gcsfs

0.5.0 with `LAZYBGEN_REMOTE_BACKEND` set per arm, two passes of 5 interleaved reads with the order swapped, medians of all 10, 2026-12-12:

| Read                      | 100k: gcsfs | obstore | ratio | 500k: gcsfs | obstore | ratio |
|---------------------------|--------|--------|------|---------|--------|------|
| Full decode               | 9.40 s | 1.60 s | 5.87 | 43.26 s | 6.38 s | 6.79 |
| Region (2000 contiguous)  | 2.50 s | 577 ms | 4.34 | 9.26 s  | 1.59 s | 5.81 |
| Scattered (1000 variants) | 2.47 s | 731 ms | 3.37 | 5.25 s  | 1.10 s | 4.79 |
| One variant               | 718 ms | 195 ms | 3.67 | 897 ms  | 313 ms | 2.86 |

The two passes agree within 8% on every ratio. obstore keeps many requests in flight with the GIL released and is the only transport that streams; gcsfs drives every request through one asyncio event loop and fetches in batches. This is a separate run from `ab_run.sh`, on one checkout, in two passes with the build order swapped, pooled by `summarize_ab.py`:

```bash
L=/path/to/lazybgen; mkdir -p tx
python benchmarks/compare_remote_builds.py --build obstore=$L:LAZYBGEN_REMOTE_BACKEND=obstore \
    --build fsspec=$L:LAZYBGEN_REMOTE_BACKEND=fsspec --bucket gs://BUCKET/PREFIX --reps 5 --output tx/remote_p1.json
python benchmarks/compare_remote_builds.py --build fsspec=$L:LAZYBGEN_REMOTE_BACKEND=fsspec \
    --build obstore=$L:LAZYBGEN_REMOTE_BACKEND=obstore --bucket gs://BUCKET/PREFIX --reps 5 --output tx/remote_p2.json
python -c "import sys; sys.path.insert(0, 'benchmarks'); import summarize_ab; summarize_ab.remote('tx', 'fsspec', 'obstore')"
```

For a quick check on your own bucket, `compare_remote_backends.py --url gs://...` reads one file through both transports in one process (not interleaved, and without a full decode).

## Version comparisons

### 0.5.0 against 0.4.0

The 2026-12-12 release run (`bench_vm.sh --base v0.4.0`). No local case was slower in both rounds by more than 5%.

Local ladder, 0.4.0 time / 0.5.0 time (>1: 0.5.0 faster), mean of two rounds. The two rounds agree within 0.11 on every cell, and `bgen`, measured alongside each build as a drift control, within 4% from 5k samples up:

| samples | full_decode | region | scattered | single |
|---------|-------------|--------|-----------|--------|
| 500     | 2.04 | 1.82 | 1.30 | 1.21 |
| 1k      | 2.13 | 1.61 | 1.35 | 1.16 |
| 5k      | 1.81 | 1.44 | 1.30 | 1.15 |
| 10k     | 1.48 | 1.37 | 1.27 | 1.19 |
| 50k     | 1.18 | 1.19 | 1.14 | 1.16 |
| 100k    | 1.15 | 1.15 | 1.14 | 1.10 |
| 500k    | 1.11 | 1.11 | 1.12 | 1.06 |

The gain is largest at small sample counts, where the work around the decode (reading the index, building the variant-info frame) is a large share of a read; 0.5.0 overlaps it with the decode.

Remote, medians of 10 reads in two interleaved passes that swapped the build order:

| Read                      | 100k: 0.4.0 | 0.5.0 | ratio | 500k: 0.4.0 | 0.5.0 | ratio |
|---------------------------|--------|--------|------|---------|--------|------|
| Full decode               | 6.64 s | 1.52 s | 4.36 | 34.91 s | 5.99 s | 5.83 |
| Region (2000 contiguous)  | 1.26 s | 556 ms | 2.26 | 6.34 s  | 1.53 s | 4.14 |
| Scattered (1000 variants) | 1.17 s | 683 ms | 1.72 | 4.14 s  | 1.15 s | 3.59 |
| One variant               | 180 ms | 193 ms | 0.93 | 346 ms  | 300 ms | 1.15 |

Every multi-variant read was faster in both passes; the full decode of the 9.1 GiB file now takes about as long as downloading it. The one-variant read does not stream, but its fresh-process time includes opening the file, where 0.5.0 adds one metadata request to check the cached index and fetches the embedded sample IDs differently: it was 10-17 ms slower in both passes at 100k samples and faster in one pass at 500k.

Upscaled suites (below), 0.4.0 / 0.5.0:

- Wide regions on a large index gain the most: 2.0-2.4x for 10k to 100k variants of a 500k-variant file.
- Small-sample decodes are 1.4-1.8x faster across every encoding at 5k x 5k (zlib and zstd; 8, 16 and 32-bit), and 1.1-1.2x at 100k samples (zlib 8 and 16-bit, zstd 8-bit).
- `region_scaling` 1.1-1.7x, `cohort` reads 1.1-1.4x, `stream` 1.0-1.2x. One 50-variant region (100k samples, 8 ms) averaged 0.93x, from 0.79x in one round and 1.06x in the other.
- `threads`: 1.2x with one thread and 1.1-1.5x at 16; time still falls monotonically out to 16 threads at every sample count.
- `point_loop` and the cohort ID mapping are unchanged.

### Earlier releases

- **0.3.0 against 0.2.0**: local full-decode and region reads 1.1-1.2x faster at 5k samples and 1.4x at 500k; remote reads unchanged.
- **0.2.0 against 0.1.0**: local full decodes 1.6-5.2x faster. Remotely, 0.2.0 added the obstore transport and batched range fetches. Measured 2026-09-04, 500k samples x 10k variants, medians of 5 interleaved reads:

| Read                      | 0.1.0 (fsspec) | 0.2.0 fsspec | 0.2.0 obstore |
|---------------------------|----------------|--------------|---------------|
| Full decode               | 37.49 s        | 33.76 s      | **31.81 s**   |
| Region (2000 contiguous)  | 9.01 s         | 7.54 s       | **5.93 s**    |
| Scattered (1000 variants) | 45.24 s        | 4.38 s       | **3.12 s**    |
| One variant               | 0.79 s         | 0.79 s       | **0.34 s**    |

## Upscaled workloads (`compare_upscaled.py`)

The ladder sweeps one axis, sample count, with everything else pinned. `compare_upscaled.py` pushes the axes it holds constant, with the same conventions (warmup, median of runs, `VmHWM` peak RSS, `bgen` as the comparison wherever it can express the workload):

| Suite | What it varies |
|---|---|
| `region_scaling` | region width, 50 to 5000 variants |
| `cohort` | sample subset, 1% / 10% / 50%, plus the ID-to-index mapping alone |
| `stream` | `iter_variants` over a whole file |
| `encoding` | zlib / zstd, 8 / 16 / 32-bit |
| `index` | 20k against 500k variants in the file |
| `point_loop` | 500 point queries on one open reader |
| `threads` | `num_threads` 1 to 16 on a 2000-variant region |

`bgen` has no sample-filtered read (its comparison decodes all samples and gathers the cohort's rows) and no thread control. lazybgen's point query also returns a one-row variant-info DataFrame, which `bgen` does not build.

```bash
python benchmarks/generate_test_bgen.py --mode ladder    # the 10k-variant files most suites use
python benchmarks/generate_test_bgen.py --mode upscale   # the encoding and index fixtures, ~4 GB
python benchmarks/compare_upscaled.py --data-dir benchmarks/test_data \
    --suite all --max-output-gb 40 --output upscaled.json
```

A suite skips any case whose fixture is absent. `--max-output-gb 40` needs the 125 GB host; the default of 8 fits a 64 GB one, and `--dtype float32` halves every output. Each result also records the first, cold call, the pages it first-touched and any disk reads, so a partly cold run is visible rather than mistaken for a regression; `--malloc-regime mmap-always` makes every run pay first-touch. The synthetic fixtures have no missing calls, so the `nan_action="mean"` imputation path is not measured.
