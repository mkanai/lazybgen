# lazybgen

[![CI](https://github.com/mkanai/lazybgen/actions/workflows/ci.yml/badge.svg)](https://github.com/mkanai/lazybgen/actions/workflows/ci.yml) [![Wheels](https://github.com/mkanai/lazybgen/actions/workflows/wheels.yml/badge.svg)](https://github.com/mkanai/lazybgen/actions/workflows/wheels.yml) [![PyPI](https://img.shields.io/pypi/v/lazybgen.svg)](https://pypi.org/project/lazybgen/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

High-performance [BGEN](https://www.chg.ox.ac.uk/~gav/bgen_format/) reader with **Google Cloud Storage and Amazon S3 partial-read support**. lazybgen reads only the variants or regions you ask for, fetching them directly from local files, GCS, or S3 via random-access byte-range reads, so there is no need to download the whole file.

It is a Cython/C++ implementation with vendored, optimized compression backends (libdeflate and zstd) compiled from source for consistent cross-platform behavior and speed (SIMD genotype parsing, parallel block decompression).

## Install

```bash
pip install lazybgen
```

For Amazon S3 support, install the `s3` extra:

```bash
pip install lazybgen[s3]
```

### From source

```bash
git clone --recursive https://github.com/mkanai/lazybgen.git
cd lazybgen
pip install .
```

Building from source requires a C/C++ compiler on Linux or macOS. Windows is not supported. The vendored `libdeflate` and `zstd` are git submodules, so clone with `--recursive` (or run `git submodule update --init --recursive`).

## Usage

```python
from lazybgen import load_bgen

# Local file
genotypes, variant_info, sample_ids = load_bgen(
    "chr1.bgen",
    region="chr1:1000000-2000000",   # partial read: only this region is fetched
)

# GCS (default credentials)
load_bgen("gs://bucket/file.bgen", index_path="gs://bucket/file.bgen.bgi")

# GCS requester-pays bucket. True bills the default project from your environment
load_bgen("gs://bucket/file.bgen", storage_options={"requester_pays": True})
# ...or pass a project id string to bill a specific project
load_bgen("gs://bucket/file.bgen", storage_options={"requester_pays": "my-billing-project"})

# Public S3 bucket (anonymous, no credentials)
load_bgen("s3://bucket/file.bgen", storage_options={"anon": True})
```

`load_bgen` returns `(genotypes, variant_info, sample_ids)`, where `genotypes` is an `(n_samples, n_variants)` `np.ndarray`, `variant_info` is a `pd.DataFrame` with columns `chrom, pos, rsid, ref, alt`, and `sample_ids` is a `list[str]`.

A `.bgi` index is required; create one with `bgenix -g file.bgen`.

### Parameters

- `file_path`: path, `gs://`, or `s3://` URL to the BGEN file
- `index_path`: `.bgi` index (defaults to `file_path + ".bgi"`)
- `sample_path`: optional local Oxford `.sample` file with one row per BGEN sample, in the BGEN's sample order (a row count that differs raises `ValueError`; the order cannot be checked); its ID_2 column overrides IDs embedded in the BGEN. Without it, sample IDs are the embedded ones or `sample_0 .. sample_{n-1}` placeholders; `BgenReader.sample_id_source` tells which
- `region`: `"chr:start-end"` to read a genomic interval
- `variant_filter`: variant subset as a dict with keys `chromosome`, `positions`, `allele1` and `allele2`, the three lists aligned element by element and the alleles matching the file exactly (see [Reading many variants](#reading-many-variants)); build it with `load_variant_filter("variants.z")`, which reads variant IDs/positions from a `.z` file (`from lazybgen import load_variant_filter`)
- `sample_ids`: subset of samples to load
- `dtype`: dosage dtype (default `float64`). `np.float32` decodes ~20% faster and uses half the memory; use it when single precision is sufficient (dosages are computed in single precision regardless, so `float64` output is the exact widening of the `float32` result, before any `nan_action="mean"` imputation)
- `show_progress`: show a progress bar while loading (default `False`)
- `nan_action`: how to handle missing dosages: `"error"` (default, raise), `"mean"` (impute with the per-variant mean of the loaded samples, or 0 with a warning when none is observed), `"omit"` (drop affected samples), or `"warn"` (keep NaNs and log a warning)
- `num_threads`: worker threads for decoding. `0` (default) decodes blocks in parallel with one worker per CPU the job may use; `1` forces single-threaded decoding; `N > 1` uses N threads (see [Parallel decode](#parallel-decode))
- `storage_options`: cloud backend kwargs, in fsspec spelling whichever transport serves them (e.g. `{"anon": True}` for public S3, `{"requester_pays": True}` to bill the env default project, or `{"requester_pays": "billing-project-id"}` for GCS requester-pays buckets)
- `remote_backend`: transport for `gs://` and `s3://` reads: `"auto"` (default), `"obstore"`, or `"fsspec"` (see [Remote transports](#remote-transports))

### Supported BGEN features

lazybgen computes alt-allele dosages and targets the most common BGEN profile:

| Feature | Support |
| --- | --- |
| Layout v1.2 / v1.3 | Yes |
| Layout v1.1 | Best-effort |
| Compression: zlib, zstd | Yes |
| Compression: none (uncompressed) | No |
| Biallelic, diploid (phased or unphased) | Yes |
| Multi-allelic (>2 alleles) | No |
| Non-diploid (ploidy != 2) | No |

Unsupported inputs raise a clear error rather than returning wrong dosages. Compress uncompressed files with `bgenix` or `qctool2` first, and prefer v1.2 / v1.3 over v1.1, which is decoded through a separate, less-exercised path.

### Reading many variants

Ask for the variants together rather than one call each. Every call pays fixed costs whatever its row count, so for 500 variants at 5000 samples (with a `.sample` file) one batched call is ~70x faster than the `load_bgen` loop below and ~25x faster than the same loop over one open `BgenReader`:

```python
from lazybgen import load_bgen
from lazybgen.reader import BgenReader

# Your variants: positions and their alleles, aligned element by element.
positions = [10_001, 25_500, 91_200]  # ...hundreds more
ref_alleles = ["A", "C", "G"]
alt_alleles = ["G", "T", "A"]

# Slow: one call, one DataFrame, per variant.
for pos in positions:
    load_bgen("chr1.bgen", region=f"chr1:{pos}-{pos}")

# Fast: one call for the whole selection.
genotypes, variant_info, sample_ids = load_bgen(
    "chr1.bgen",
    variant_filter={
        "chromosome": "chr1",
        "positions": positions,
        "allele1": ref_alleles,
        "allele2": alt_alleles,
    },
)

# Also fast, and memory-bounded: stream a contiguous range.
with BgenReader("chr1.bgen") as reader:
    for info, dosage in reader.iter_variants(region_chrom="chr1", region_start=10_000, region_end=100_000):
        ...
```

All four keys are required, and the alleles must match the file exactly, in the same order; a filter that matches nothing raises rather than returning an empty result.

### Memory

A local file is memory-mapped and read in place, so a read costs about the matrix it returns: at 500k samples a 2000-variant float64 region peaks at 9.4 GiB, against 7.5 GiB through the `bgen` package. Ask for `dtype=np.float32` when single precision is enough (dosages are computed in single precision either way), which halves the memory and decodes ~20% faster, or stream with `iter_variants` to avoid materializing the matrix at all.

### Streaming large files

For files too large to hold at once, `BgenReader.iter_variants()` streams variants in memory-bounded blocks: `O(n_samples x block_size)` dosages, plus the index records of the selected variants, which it resolves up front. It yields `(info, dosage)` per variant, where `info` is a `dict` with keys `chrom, pos, rsid, ref, alt` and `dosage` is a 1-D array of per-sample dosages (NaN for missing):

```python
from lazybgen.reader import BgenReader

with BgenReader("chr1.bgen") as reader:
    for info, dosage in reader.iter_variants():
        ...  # info["pos"]; dosage.shape == (reader.nsamples,)
```

It accepts the same `region_chrom/region_start/region_end`, `variant_filter`, `sample_indices`, and `dtype` selection as `load_variants`; `block_size` auto-scales to a fixed memory budget unless given.

### Parallel decode

Decoding runs in parallel across CPU cores by default, byte-identical to single-threaded decoding, for `float32` and `float64` output (other dtypes decode serially), including sample-filtered reads: on a 16 vCPU machine at 100k samples, a full decode is ~12x faster than with `num_threads=1`. `num_threads=0` (default) starts up to one worker per CPU the job may use, `1` decodes on one thread, and `N > 1` uses up to N. On Linux the default follows the thread's CPU affinity and the cgroup CPU quota, so a SLURM job, `taskset`, or a container limited to 4 CPUs gets 4 workers.

```python
# Parallel by default (one worker per CPU the job may use)
genotypes, variant_info, sample_ids = load_bgen("chr1.bgen")

# Force single-threaded decoding
load_bgen("chr1.bgen", num_threads=1)

# BgenReader takes the same num_threads control
with BgenReader("chr1.bgen", num_threads=8) as reader:
    dosages, info = reader.load_variants(region_chrom="chr1", region_start=1, region_end=1_000_000)
```

### Remote transports

`gs://` reads go through [**obstore**](https://developmentseed.org/obstore/), which does HTTP and TLS in Rust with the GIL released, so many range requests are in flight at once; a `float32` or `float64` load of two or more variants streams them, decoding each as it lands. `s3://` goes through **fsspec** (`s3fs`, `pip install lazybgen[s3]`), because obstore's S3 store assumes the `us-east-1` region and does not read `~/.aws/credentials`, `AWS_PROFILE` or SSO. `storage_options` are spelled the same way for either transport, and requester-pays works on both. Against gcsfs, obstore makes a read 3-7x faster end to end: 3-4x for one variant and 6-7x for a full decode ([benchmarks](benchmarks/README.md#obstore-against-gcsfs)).

`remote_backend` (`"auto"`, `"obstore"`, `"fsspec"`) overrides the choice per reader, and `LAZYBGEN_REMOTE_BACKEND` per process; `"auto"` falls back to fsspec whenever obstore is unavailable or cannot express one of your `storage_options`.

**Multiprocessing**: open remote readers in each worker; a remote reader opened before `fork()` raises `RuntimeError` in the child (local readers carry over). obstore's runtime does not survive `fork()`, the default start method on Linux before Python 3.14, so with `"auto"` a reader opened in the child of a process that has already read falls back to fsspec (and cannot read zonal "Rapid" buckets). Use the `spawn` or `forkserver` start method to keep obstore in workers.

### Remote `.bgi` index caching

Genotype data is read in place via byte ranges, but a remote `.bgi` index is downloaded once to a local cache (`lazybgen-bgi-cache` under the system temp dir, or `LAZYBGEN_BGI_CACHE_DIR`). Entries are keyed by the full URL and the object's version, so a replaced index is downloaded again; checking costs one metadata request on an index's first open in a process, repeated on opens at least a minute later.

### Build info

`from lazybgen import get_build_info` returns the compression backend the package was built against (vendored libdeflate / zstd, or system libraries).

## Performance

Measured for 0.5.0 on a 16 vCPU n2 VM; [benchmarks/README.md](benchmarks/README.md) has the full tables, peak memory, version comparisons, and methodology.

**Local**, against the [`bgen`](https://pypi.org/project/bgen/) package on the same files (10k variants; speedup, with lazybgen's wall time in parentheses):

| Workload                  | 5k samples (94 MiB) | 50k (931 MiB) | 500k (9.1 GiB) |
|---------------------------|--------------------|----------------|----------------|
| Full decode               | 22.5x (38 ms)      | 25.9x (314 ms) | 25.8x (3.08 s) |
| Region (2000 variants)    | 15.8x (12 ms)      | 25.0x (66 ms)  | 25.4x (633 ms) |
| Scattered (1000 variants) | 8.8x (12 ms)       | 21.0x (41 ms)  | 25.2x (326 ms) |

**Remote**: a local-only reader must download the whole file first, so its cost tracks file size; lazybgen fetches only the variants you ask for, so once the index is cached its cost tracks the selection and **does not grow with the file**. Each cell is lazybgen's speedup over downloading the file (`gcloud storage cp`, same-region bucket) and then reading it locally, with that baseline in parentheses:

| Read (500k samples)       | lazybgen `gs://` | 10k var (9.1 GiB) | 50k var (45 GiB) | 100k var (91 GiB) |
|---------------------------|------------------|------------------|-----------------|------------------|
| One variant               | **0.30 s**       | ~22x (6.6 s)     | ~110x (33 s)    | ~220x (66 s)     |
| Region (2000 contiguous)  | **1.53 s**       | 4.7x (7.2 s)     | ~22x (34 s)     | ~44x (67 s)      |
| Scattered (1000 variants) | **1.15 s**       | 6.0x (6.9 s)     | ~29x (33 s)     | ~58x (66 s)      |

lazybgen's times are with the `.bgi` index already cached; the first open of a file downloads it (79 MB for 500k variants, 0.12 s here), and an index grows with the variant count. Only the 9.1 GiB download is measured; the larger columns scale it by size and assume the same read time on a larger file of the same layout. A same-region link is the download's best case.

## License

MIT

## Citation

Kanai, M. et al. [Population-scale immune multiome atlas reveals regulatory disease mechanisms](https://doi.org/10.1038/s41586-026-11078-2). _Nature_ **659**, 729–743 (2026)

## Contact

Masahiro Kanai (<mkanai@broadinstitute.org>)
