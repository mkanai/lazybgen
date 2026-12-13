"""Utilities for BGEN file handling."""

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# All storage_options participate in the remote .bgi cache identity, because any
# of them (credential scope, billing project, anon-vs-authed, custom endpoint)
# can change WHICH bytes a fetch returns. To avoid under-invalidating, every
# option value is discriminated on. Two value-handling policies keep secrets out
# of the (non-secret) cache-key material:
#   - cache-relevant, plainly-non-secret keys are folded in by value (readable);
#   - all other keys, including secret-looking ones (token/key/secret/...), are
#     folded in by a short sha256 digest of their value, so a changed credential
#     scope or endpoint still busts the cache WITHOUT the raw value ever appearing
#     verbatim in the discriminator.
_CACHE_RELEVANT_OPTION_KEYS = ("anon", "requester_pays", "project")
_SECRET_OPTION_KEY_HINTS = ("token", "key", "secret", "credential", "password", "cred")

# Single source of truth for "what counts as a remote (cloud) path".
REMOTE_SCHEMES = ("gs://", "s3://")

# fsspec registers gcsfs under "gs"/"gcs" and s3fs under "s3"; map scheme -> pip pkg.
_PACKAGE_FOR_SCHEME = {"gs": "gcsfs", "s3": "s3fs"}

# Transports that can serve a remote read. "obstore" runs HTTP and TLS in Rust
# with the GIL released, which lets one process overlap several range requests
# instead of funnelling them through fsspec's single event loop; "fsspec" is
# gcsfs / s3fs. "auto" prefers obstore when it is importable and can express the
# caller's storage_options, and falls back to fsspec otherwise. obstore ships as
# a dependency, but the fallback stays supported: a user can deselect it, and
# some storage_options have no obstore equivalent.
REMOTE_BACKENDS = ("auto", "fsspec", "obstore")
_DEFAULT_REMOTE_BACKEND = "auto"

# Schemes "auto" will hand to obstore. s3:// is deliberately absent: obstore's S3
# store does not resolve a bucket's region (it assumes us-east-1 and fails with a
# redirect error elsewhere) and its credential chain skips ~/.aws/credentials,
# AWS_PROFILE and SSO, all of which s3fs handles. Both would turn working 0.1.0
# code into an error, and neither is covered by a test we can run, so S3 keeps the
# transport it has. remote_backend="obstore" still selects it explicitly.
_OBSTORE_AUTO_SCHEMES = ("gs", "gcs")


def is_remote_path(path: str) -> bool:
    """Return True if ``path`` is a cloud URL handled by a remote backend."""
    return path.startswith(REMOTE_SCHEMES)


# Since gcsfs 2026.10, ``gcsfs.GCSFileSystem`` is an extended class that looks up
# each bucket's type over gRPC before opening a file whenever credentials are
# available. In a forked child that lookup can hang forever (or crash) with no
# error. It was observed on Linux and macOS after the parent read through fsspec,
# and on macOS also after the parent read only through obstore, which builds no
# gcsfs filesystem; the parent's gRPC state can equally come from gcsfs use
# outside lazybgen. Rather than guess which parents are safe, every forked child uses
# gcsfs's core class, which reads over plain HTTP. The cost is that a forked
# child cannot read zonal ("Rapid") buckets, which need gRPC. Unforked processes
# keep the exported class unchanged. A process that imports lazybgen only after
# being forked is not detected; import lazybgen before forking workers.
_forked = False
_logged_core_switch = False


def _mark_forked() -> None:
    # Each process checks its first open of an index against the bucket; a
    # child does not inherit its parent's checked entries.
    _bgi_memory_cache.clear()
    # Only plain writes: at-fork hooks must not take locks or import modules.
    # The cache lock may have been held by a parent thread; start a fresh one.
    global _forked, _bgi_cache_lock
    _bgi_cache_lock = threading.Lock()
    _forked = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_mark_forked)


def _gcsfs_classes():
    """Return gcsfs's (exported, core) filesystem classes."""
    try:
        import gcsfs
        from gcsfs.core import GCSFileSystem as core
    except ImportError as exc:
        raise ImportError("gcsfs is required for gs:// support. Install with: pip install gcsfs") from exc
    return gcsfs.GCSFileSystem, core


def gcs_filesystem_class(candidate=None):
    """Return the gcsfs class to use in this process for ``candidate``.

    ``candidate`` defaults to the class gcsfs exports. In a forked child, gcsfs's
    exported extended class is swapped for its core class (see the comment
    above); any other class, such as a user-registered ``gs`` implementation, is
    returned unchanged.
    """
    global _logged_core_switch
    exported, core = _gcsfs_classes()
    if candidate is None:
        candidate = exported
    if _forked and candidate is exported and exported is not core:
        if not _logged_core_switch:
            _logged_core_switch = True
            logger.info(
                "Forked process: gs:// reads use gcsfs's core (HTTP-only) filesystem, because the "
                "extended one can hang after fork(). Zonal buckets are not readable here; use the "
                "'spawn' or 'forkserver' multiprocessing start method to read them."
            )
        return core
    return candidate


def gcs_filesystem(**storage_options):
    """Build the gcsfs filesystem for this process (see ``gcs_filesystem_class``)."""
    return gcs_filesystem_class()(**storage_options)


def resolve_remote_backend(path: str, storage_options: Optional[Dict] = None, backend: Optional[str] = None) -> str:
    """Pick the transport for a remote path: ``"fsspec"`` or ``"obstore"``.

    ``backend`` is the caller's preference (``"auto"``, ``"fsspec"`` or
    ``"obstore"``); when it is None the ``LAZYBGEN_REMOTE_BACKEND`` environment
    variable is consulted, then the default of ``"auto"``.

    ``"auto"`` chooses obstore only for the schemes in ``_OBSTORE_AUTO_SCHEMES``
    (``gs://`` today, not ``s3://``), only when obstore is installed and usable in
    this process, and only when every entry in ``storage_options`` has an obstore
    equivalent, so an option that would otherwise be silently dropped (and change
    which bytes are read) sends the read back to fsspec instead. Asking for
    ``"obstore"`` explicitly raises rather than falling back.
    """
    if backend is None:
        backend = os.environ.get("LAZYBGEN_REMOTE_BACKEND") or _DEFAULT_REMOTE_BACKEND
    backend = backend.lower()
    if backend not in REMOTE_BACKENDS:
        raise ValueError(f"remote_backend must be one of {REMOTE_BACKENDS}, got {backend!r}")
    if backend == "fsspec":
        return "fsspec"

    from . import obstore_backend

    scheme = path.split("://", 1)[0]
    if backend == "obstore":
        if obstore_backend.fork_broken():
            raise RuntimeError(
                "remote_backend='obstore' cannot be used in this process: it was forked "
                "from a parent that had already read through obstore, and obstore's "
                "runtime does not survive fork(), so a read here would hang. Use the "
                "'spawn' or 'forkserver' multiprocessing start method, or "
                "remote_backend='fsspec'."
            )
        if not obstore_backend.is_available():
            raise ImportError(
                "remote_backend='obstore' requires the obstore package, which lazybgen "
                "normally installs: pip install obstore"
            )
        # Raises UnsupportedStorageOption naming the offending key.
        obstore_backend.translate_storage_options(scheme, storage_options)
        return "obstore"

    if obstore_backend.fork_broken():
        # A forked child inherits a dead obstore runtime. Falling back keeps the
        # read working (slower) where using obstore would hang with no error.
        logger.warning(
            "This process was forked after a remote read, so obstore is unusable here "
            "and the read falls back to fsspec. Use the 'spawn' or 'forkserver' "
            "multiprocessing start method to keep the faster transport."
        )
        return "fsspec"
    if scheme not in _OBSTORE_AUTO_SCHEMES:
        return "fsspec"
    return "obstore" if obstore_backend.can_handle(scheme, storage_options) else "fsspec"


def choose_remote_block_size(nsamples: int, offsets) -> int:
    """Pick a remote readahead block size (bytes) for a variant selection.

    Random-access remote reads over-fetch by one readahead block per seek. A
    large block is desirable for a dense/contiguous selection (it coalesces
    neighboring variants into shared range GETs) but pure waste for a scattered
    one (each isolated seek drags a full block). Given the variants' file
    offsets, return a multi-variant block when they are packed and a one-variant
    block when they are scattered. The C++ reader clamps the value to a sane
    range, so this returns the raw estimate.

    Returns 0 when there is nothing to read (caller should leave the block
    unchanged). Cost is dominated by sorting the offsets once, negligible next
    to the per-variant network reads the block size governs.
    """
    n = len(offsets)
    if n == 0:
        return 0
    # Estimate one variant's on-disk record from the sample count: ~2 bytes per
    # sample for a biallelic 8-bit genotype payload, plus the per-variant
    # metadata read window.
    vsize = int(nsamples) * 2 + 128 * 1024
    if n == 1:
        return vsize

    # Classify density by the median gap between position-adjacent variants.
    ordered = sorted(offsets)
    gaps = sorted(ordered[i + 1] - ordered[i] for i in range(n - 1))
    med_gap = gaps[len(gaps) // 2]
    if med_gap <= vsize + vsize // 2:
        # Dense: variants are essentially adjacent; coalesce several per block.
        return vsize * 8
    # Scattered: fetch ~one variant per seek instead of a large block.
    return vsize


def _bgi_cache_dir() -> str:
    """Directory used to cache downloaded remote .bgi indexes.

    Honors the ``LAZYBGEN_BGI_CACHE_DIR`` environment variable; otherwise uses a
    dedicated subdirectory of the system temp dir. Never the current working
    directory.
    """
    override = os.environ.get("LAZYBGEN_BGI_CACHE_DIR")
    if override:
        return override
    return os.path.join(tempfile.gettempdir(), "lazybgen-bgi-cache")


def _storage_options_discriminator(storage_options: Optional[Dict]) -> str:
    """Stable, non-secret discriminator string derived from storage_options.

    The remote .bgi cache identity is (URL, this discriminator): an index fetched
    under one credential scope / billing project / anon-vs-authed / endpoint
    setting is never reused under another. The discriminator is built from a
    NORMALIZED, sorted view of the options so dict ordering does not matter and
    identical options always collapse to the same value, while DIFFERENT values
    always diverge (no under-invalidation).

    Raw secret material never appears verbatim in the result. Cache-relevant,
    plainly-non-secret keys (anon/requester_pays/project) are included by value
    for readability; every other key, including secret-looking ones
    (token/key/secret/credential/password/cred), is folded in as a short sha256
    digest of its value. So two different credentials (or endpoints) yield two
    different cache keys, but the credential itself is not embedded.
    """
    if not storage_options:
        return ""

    normalized = {}
    for key in sorted(storage_options):
        lowered = key.lower()
        if key in _CACHE_RELEVANT_OPTION_KEYS and not any(hint in lowered for hint in _SECRET_OPTION_KEY_HINTS):
            # Plainly-non-secret, cache-relevant option: include by value.
            normalized[key] = storage_options[key]
        else:
            # Everything else (secret-looking keys and any other option that can
            # affect which bytes are read, e.g. an S3 endpoint or profile): fold in
            # a short digest of the value. This discriminates on a changed value
            # without ever embedding the raw value (which could be a credential).
            raw = json.dumps(storage_options[key], sort_keys=True, default=str)
            normalized[key] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    return json.dumps(normalized, sort_keys=True, default=str)


def _local_bgi_cache_path(bgi_path: str, storage_options: Optional[Dict] = None) -> str:
    """Local cache path for a remote .bgi, keyed by the full URL and storage_options.

    Keying by the full URL (not just the basename) avoids collisions between
    same-named indexes in different buckets and avoids silently reusing an
    unrelated local file that happens to share the basename. Folding in a
    non-secret discriminator of storage_options means an index fetched under one
    credential / billing project / anon-vs-authed setting is not reused under a
    different one. See ``_storage_options_discriminator`` for what is (and is not)
    hashed.
    """
    key = bgi_path + "\x00" + _storage_options_discriminator(storage_options)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    # The digest identifies the index; the name is kept for readability, its
    # last 200 bytes only, so the versioned name stays within the usual
    # 255-byte limit on a file name.
    name = os.path.basename(bgi_path).encode("utf-8")[-200:].decode("utf-8", "ignore")
    return os.path.join(_bgi_cache_dir(), f"{digest}-{name}")


# Global BGI memory cache to avoid repeated downloads. Keyed by (remote URL,
# storage_options discriminator) so an index fetched under different credentials
# / billing project / anon-vs-authed is not reused. The value is the local path
# and when it was last checked against the bucket (time.monotonic()), in one
# entry so a lookup never pairs one version's path with another's check time.
_bgi_memory_cache: Dict[str, Tuple[str, float]] = {}
_bgi_cache_lock = threading.Lock()
_BGI_RECHECK_SECONDS = 60.0


def _remember_bgi(mem_key: str, path: str, checked: float) -> None:
    """Record a checked index, unless a check that started later already has:
    an overlapping older check must not bring back an older version."""
    with _bgi_cache_lock:
        entry = _bgi_memory_cache.get(mem_key)
        if entry is None or entry[1] <= checked:
            _bgi_memory_cache[mem_key] = (path, checked)


def ensure_local_bgi(bgi_path: str, storage_options: Optional[Dict] = None, backend: Optional[str] = None) -> str:
    """
    Ensure BGI file is available locally, downloading from a remote URL if needed.

    Downloads a remote (gs:// or s3://) index into a temp cache directory (NOT the
    current working directory; see ``_bgi_cache_dir``) and reuses it on later
    calls. The cache identity is (remote URL, a non-secret discriminator of
    ``storage_options``), so an index fetched under one credential / billing
    project / anon-vs-authed setting is not reused under a different one. The
    download is atomic: bytes land in a unique temp file in the cache directory
    and are then ``os.replace``-d into place, so a concurrent reader never sees a
    partial file and a failed download is not cached.

    Parameters
    ----------
    bgi_path : str
        Path to BGI file (local or gs:// / s3://)
    storage_options : dict, optional
        Extra keyword arguments forwarded to ``fsspec.filesystem`` (e.g.
        ``{"requester_pays": True}`` for GCS requester-pays buckets, or
        ``{"anon": True}`` for public buckets).
    backend : str, optional
        Transport preference, as for :func:`resolve_remote_backend`.

    Returns
    -------
    str
        Local path to BGI file
    """
    # If already local, return as-is
    if not is_remote_path(bgi_path):
        return bgi_path

    # The in-process cache key folds in the storage_options discriminator so an
    # index fetched under different credentials/billing is not reused.
    mem_key = bgi_path + "\x00" + _storage_options_discriminator(storage_options)

    # Check memory cache first
    # An index checked against the bucket within the last _BGI_RECHECK_SECONDS
    # is used as is; after that the next open checks it again (one metadata
    # request), so a long-running session sees a replaced index.
    # Read once, never deleted here: threads opening readers concurrently
    # must not race over removing an entry.
    entry = _bgi_memory_cache.get(mem_key)
    if entry is not None:
        cached_path, checked_at = entry
    if (entry is not None
            and time.monotonic() - checked_at < _BGI_RECHECK_SECONDS
            and os.path.exists(cached_path)):
        logger.debug(f"Using BGI from memory cache: {cached_path}")
        return cached_path

    # Cache under a dedicated directory keyed by a hash of (full URL,
    # storage_options), so same-named indexes in different buckets do not collide,
    # an unrelated local file is never silently reused, and an index fetched under
    # different credentials is not reused.
    local_path = _local_bgi_cache_path(bgi_path, storage_options)
    cache_dir = os.path.dirname(local_path)
    os.makedirs(cache_dir, exist_ok=True)

    scheme = bgi_path.split("://", 1)[0]
    pkg = _PACKAGE_FOR_SCHEME.get(scheme, f"{scheme}fs")

    max_retries = 3
    retry_delay = 1.0

    # The index is downloaded through the same transport the genotype reads will
    # use, so a caller that has only one of the two backends installed still works.
    use_obstore = resolve_remote_backend(bgi_path, storage_options, backend) == "obstore"

    for attempt in range(max_retries):
        try:
            if use_obstore:
                from .obstore_backend import ObstoreFileSystem

                ofs = ObstoreFileSystem(**(storage_options or {}))
                download = ofs.download
                fingerprint = ofs.fingerprint
            else:
                import fsspec

                if _forked and scheme == "gs":
                    # Keep the registry's choice unless it is gcsfs's extended class.
                    fs_class = gcs_filesystem_class(fsspec.get_filesystem_class(scheme))
                    fs = fs_class(**(storage_options or {}))
                else:
                    fs = fsspec.filesystem(scheme, **(storage_options or {}))
                download = fs.get

                def fingerprint(path, fs=fs):
                    # Fresh metadata, not an answer from a directory listing
                    # cached before the index was replaced.
                    invalidate = getattr(fs, "invalidate_cache", None)
                    if invalidate is not None:
                        invalidate(path)
                    return _fsspec_fingerprint(fs.info(path))

            # The cache holds one file per remote version of the index, named
            # by its fingerprint, so a cached file is reused only if the remote
            # index has not been replaced since (one metadata request per
            # process; the in-process cache above skips it), and a file once
            # published never changes.
            # Each attempt orders its result by when its own check started.
            check_started = time.monotonic()
            remote_id = fingerprint(bgi_path)
            versioned = _versioned_bgi_path(local_path, remote_id)
            if os.path.exists(versioned):
                logger.info(f"Using cached BGI file: {versioned}")
                # Mark it in use, so another job's prune of versions untouched
                # for a day leaves it alone.
                try:
                    os.utime(versioned)
                except OSError:
                    pass
                _remember_bgi(mem_key, versioned, check_started)
                return versioned

            logger.info(f"Downloading BGI index from {bgi_path} to {local_path}...")
            # Download to a unique temp file in the SAME directory, then atomically
            # rename into place. os.replace is atomic on a single filesystem, so a
            # concurrent process never observes a partially written .bgi and a
            # failed/truncated download is never cached at the final path.
            fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix=".tmp-", suffix=".bgi")
            os.close(fd)
            try:
                download(bgi_path, tmp_path)
                # obstore pins its requests to the version it looked up; an
                # fsspec transfer is not pinned, so check that the object it
                # read is still the one the name says.
                if not use_obstore and fingerprint(bgi_path) != remote_id:
                    raise RuntimeError(f"{bgi_path} changed during the download")
                os.replace(tmp_path, versioned)
            except BaseException:
                # Clean up the partial temp file on any failure.
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                raise
            logger.info("BGI index downloaded successfully")
            _remove_other_versions(local_path, versioned)
            _remember_bgi(mem_key, versioned, check_started)
            return versioned
        except ImportError as e:
            raise ImportError(f"{pkg} is required for {scheme}:// support. Install with: pip install {pkg}") from e
        except Exception as e:
            # A missing object, a denied permission or a failed certificate
            # check will not change on a retry; only transient errors are retried.
            if _is_permanent_error(e):
                raise RuntimeError(f"Failed to download BGI file from {bgi_path}: {e}") from e
            if attempt < max_retries - 1:
                logger.warning(f"BGI download attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise RuntimeError(f"Failed to download BGI file from {bgi_path} after {max_retries} attempts: {e}")

    # Unreachable for max_retries >= 1 (the loop always returns or raises), but
    # guards the type contract and a misconfigured max_retries <= 0.
    raise RuntimeError(f"Failed to download BGI file from {bgi_path}")


def object_fingerprint(size: Any, version: Any = None, etag: Any = None) -> str:
    """Identity of one version of a remote object, the same whichever transport
    read the metadata: its size plus its generation or version when the store
    reports one (GCS generation, S3 VersionId), else its ETag."""
    # S3 reports the version "null" for an object written while versioning was
    # off or suspended, and keeps it when the object is replaced.
    if version not in (None, "", "null"):
        return f"size={int(size)}|version={version}"
    if etag not in (None, ""):
        return f"size={int(size)}|etag={str(etag).strip(chr(34))}"
    return f"size={int(size)}"


def _fsspec_fingerprint(info: Dict) -> str:
    """object_fingerprint from an fsspec info() dict (gcsfs and s3fs name the
    fields differently)."""
    version = info.get("generation") or info.get("VersionId") or info.get("version_id")
    etag = info.get("ETag") or info.get("etag")
    return object_fingerprint(info["size"], version, etag)


def _versioned_bgi_path(local_path: str, remote_id: str) -> str:
    """The cache file for one remote version of an index."""
    tag = hashlib.sha256(remote_id.encode("utf-8")).hexdigest()[:12]
    directory, name = os.path.split(local_path)
    digest, _, rest = name.partition("-")
    return os.path.join(directory, f"{digest}-{tag}-{rest}")


_STALE_VERSION_SECONDS = 24 * 3600


def _remove_other_versions(local_path: str, keep: str) -> None:
    """Delete cached copies of other versions of this index that have not been
    touched for a day (best effort): a version published just now by another
    job may still be about to be opened."""
    cutoff = time.time() - _STALE_VERSION_SECONDS
    directory, name = os.path.split(local_path)
    digest, _, rest = name.partition("-")
    try:
        entries = os.listdir(directory)
    except OSError:
        return
    for entry in entries:
        path = os.path.join(directory, entry)
        if path == keep or not entry.startswith(digest + "-"):
            continue
        if entry == name or entry.endswith("-" + rest) or entry == name + ".id":
            try:
                if os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError:
                pass


def _is_permanent_error(e: BaseException) -> bool:
    """Whether a download error is one a retry cannot fix."""
    if isinstance(e, (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError)):
        return True
    # obstore's own errors carry neither an errno class nor a status code.
    if type(e).__name__ in ("NotFoundError", "PermissionDeniedError", "UnauthenticatedError"):
        return True
    code = getattr(e, "code", None) or getattr(e, "status", None)
    if code in (401, 403, 404):
        return True
    message = str(e)
    # gcsfs raises a plain OSError("Forbidden: ...") for a 403. A failed
    # certificate check reads as OpenSSL's text, or rustls's under obstore.
    return ((isinstance(e, OSError) and message.startswith("Forbidden"))
            or "CERTIFICATE_VERIFY_FAILED" in message
            or "certificate verify failed" in message
            or "InvalidCertificate" in message)


def clear_bgi_cache() -> None:
    """Clear the BGI memory cache."""
    # The dict is mutated in place (cleared), never rebound, so no `global` needed.
    _bgi_memory_cache.clear()
    logger.debug("BGI memory cache cleared")


def get_bgi_cache_info() -> Dict[str, str]:
    """Get information about cached BGI files."""
    return {key: entry[0] for key, entry in list(_bgi_memory_cache.items())}
