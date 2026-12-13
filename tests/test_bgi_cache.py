"""Unit tests for the BGI index cache and remote .bgi download.

These cover ``lazybgen.remote.ensure_local_bgi`` and the cache-key helpers with
mocked filesystems. They are network-free; the live remote read path is covered
by the integration tests in test_gcs.py.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from lazybgen.remote import _versioned_bgi_path

_INFO = {"size": 13, "etag": "e1"}
_ID = "size=13|etag=e1"

from lazybgen.remote import (
    _local_bgi_cache_path,
    _storage_options_discriminator,
    clear_bgi_cache,
    ensure_local_bgi,
    get_bgi_cache_info,
)

# ==================== Memory cache ====================


class TestBGIMemoryCache:
    """Test BGI memory cache functionality."""

    def setup_method(self):
        """Clear cache before each test."""
        clear_bgi_cache()

    def test_cache_starts_empty(self):
        """Test that cache starts empty."""
        cache_info = get_bgi_cache_info()
        assert len(cache_info) == 0

    def test_local_path_not_cached(self):
        """Test that local paths are not cached."""
        local_path = "/tmp/test.bgi"
        result = ensure_local_bgi(local_path)
        assert result == local_path
        assert len(get_bgi_cache_info()) == 0

    def test_gcs_path_cached_after_download(self, tmp_path, monkeypatch):
        """Test that GCS paths are cached after successful download."""
        gcs_path = "gs://bucket/test.bgi"
        monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
        expected_local = _versioned_bgi_path(_local_bgi_cache_path(gcs_path), _ID)

        # Mock fsspec to simulate download
        mock_fs = MagicMock()
        mock_fs.info.return_value = dict(_INFO)
        mock_fs.get = MagicMock()

        with patch("fsspec.filesystem", return_value=mock_fs):
            ensure_local_bgi(gcs_path, backend="fsspec")

            # Download is targeted at a temp file in the hashed cache dir (atomic
            # download), then os.replace-d into place; never the CWD or final path.
            mock_fs.get.assert_called_once()
            called_src, called_dst = mock_fs.get.call_args.args
            assert called_src == gcs_path
            assert os.path.dirname(called_dst) == str(tmp_path)
            assert os.path.basename(called_dst).startswith(".tmp-")
            assert called_dst != expected_local
            assert os.path.dirname(expected_local) == str(tmp_path)

            # Check cache: keyed by (URL, storage_options discriminator); value is
            # the final atomic path.
            cache_info = get_bgi_cache_info()
            assert len(cache_info) == 1
            (cache_key,) = list(cache_info.keys())
            assert cache_key.startswith(gcs_path)
            assert cache_info[cache_key] == expected_local

    def test_cache_reuse(self, tmp_path, monkeypatch):
        """Test that cached paths are reused without re-downloading."""
        gcs_path = "gs://bucket/test.bgi"
        monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
        expected_local = _versioned_bgi_path(_local_bgi_cache_path(gcs_path), _ID)

        # Create the cached BGI file of the version the remote still holds
        os.makedirs(os.path.dirname(expected_local), exist_ok=True)
        with open(expected_local, "w") as f:
            f.write("dummy content")

        # First call - should reuse the cached file after one metadata lookup,
        # no download
        with patch("fsspec.filesystem") as mock_fs_factory:
            mock_fs = MagicMock()
            mock_fs.info.return_value = {"size": 13, "etag": "e1"}
            mock_fs_factory.return_value = mock_fs
            result1 = ensure_local_bgi(gcs_path, backend="fsspec")
            assert result1 == expected_local
            mock_fs.get.assert_not_called()

        # Second call - should use memory cache, no download
        with patch("fsspec.filesystem") as mock_fs_factory:
            result2 = ensure_local_bgi(gcs_path, backend="fsspec")
            assert result2 == result1
            mock_fs_factory.assert_not_called()

    def test_cache_clear(self):
        """Test cache clearing functionality."""
        # Add something to cache by checking a GCS path
        gcs_path = "gs://bucket/test.bgi"

        # Mock the download to populate cache
        with patch("fsspec.filesystem") as mock_fs_factory:
            mock_fs = MagicMock()
            mock_fs.get = MagicMock()
            mock_fs_factory.return_value = mock_fs

            with patch("os.path.exists", return_value=True):
                ensure_local_bgi(gcs_path, backend="fsspec")

        # Verify cache has content
        assert len(get_bgi_cache_info()) > 0

        # Clear cache
        clear_bgi_cache()
        assert len(get_bgi_cache_info()) == 0


# ==================== Download ====================


class TestBGIDownload:
    """Test BGI download functionality."""

    def setup_method(self):
        """Clear the memory cache before each test for isolation."""
        clear_bgi_cache()

    def test_download_with_retry(self, tmp_path, monkeypatch):
        """Test that download retries on failure."""
        gcs_path = "gs://bucket/test.bgi"
        monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
        expected_local = _versioned_bgi_path(_local_bgi_cache_path(gcs_path), _ID)

        # Mock fsspec.filesystem to fail twice then succeed
        mock_fs = MagicMock()
        mock_fs.info.return_value = dict(_INFO)
        mock_fs.get = MagicMock(
            side_effect=[
                Exception("Network error"),
                Exception("Timeout"),
                None,  # Success on third try
            ]
        )

        with patch("fsspec.filesystem", return_value=mock_fs):
            with patch("time.sleep"):  # Speed up test
                result = ensure_local_bgi(gcs_path, backend="fsspec")
                assert result == expected_local
                assert mock_fs.get.call_count == 3

    def test_download_failure_after_retries(self, tmp_path):
        """Test that download fails after max retries."""
        gcs_path = "gs://bucket/test.bgi"

        original_cwd = os.getcwd()
        try:
            os.chdir(tmp_path)

            # Mock fsspec.filesystem to always fail
            mock_fs = MagicMock()
            mock_fs.get = MagicMock(side_effect=Exception("Persistent error"))

            with patch("fsspec.filesystem", return_value=mock_fs):
                with patch("time.sleep"):  # Speed up test
                    with pytest.raises(RuntimeError, match="Failed to download BGI file"):
                        ensure_local_bgi(gcs_path, backend="fsspec")
                    assert mock_fs.get.call_count == 3  # Should try 3 times
        finally:
            os.chdir(original_cwd)

    def test_backend_not_installed(self, tmp_path, monkeypatch):
        """Friendly ImportError when the fsspec backend package is missing."""
        # Isolate the cache dir so no previously cached file short-circuits the
        # download attempt.
        monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
        with patch("fsspec.filesystem", side_effect=ImportError("No module named gcsfs")):
            with pytest.raises(ImportError, match="gcsfs is required"):
                ensure_local_bgi("gs://bucket/test.bgi", backend="fsspec")
        with patch("fsspec.filesystem", side_effect=ImportError("No module named s3fs")):
            with pytest.raises(ImportError, match="s3fs is required"):
                ensure_local_bgi("s3://bucket/test.bgi", backend="fsspec")

    def test_passes_storage_options_for_s3(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
        captured = {}

        def fake_filesystem(scheme, **kwargs):
            captured["scheme"] = scheme
            captured["kwargs"] = kwargs
            m = MagicMock()
            m.get = MagicMock(side_effect=lambda src, dst: open(dst, "w").close())
            return m

        with patch("fsspec.filesystem", side_effect=fake_filesystem):
            ensure_local_bgi("s3://bucket/test.bgi", storage_options={"requester_pays": True}, backend="fsspec")
        assert captured["scheme"] == "s3"
        assert captured["kwargs"] == {"requester_pays": True}


# ==================== Cache key / path ====================


def test_bgi_cache_path_not_in_cwd():
    local = _local_bgi_cache_path("gs://bucket/path/data.bgen.bgi")
    # Must not pollute the current working directory.
    assert os.path.isabs(local)
    assert os.path.dirname(local) != os.getcwd()
    assert os.path.basename(local).endswith("data.bgen.bgi")


def test_bgi_cache_path_no_collision_for_same_basename():
    # Same basename, different buckets/paths must map to different local files.
    a = _local_bgi_cache_path("gs://bucket-a/data.bgen.bgi")
    b = _local_bgi_cache_path("gs://bucket-b/data.bgen.bgi")
    c = _local_bgi_cache_path("s3://bucket-a/data.bgen.bgi")
    assert a != b
    assert a != c
    # Stable for the same URL.
    assert a == _local_bgi_cache_path("gs://bucket-a/data.bgen.bgi")


def test_bgi_cache_key_varies_with_storage_options():
    url = "gs://bucket/data.bgen.bgi"
    # Two different storage_options must produce different cache keys, so an index
    # fetched under one credential/billing setup is not reused under another.
    anon = _local_bgi_cache_path(url, {"anon": True})
    authed = _local_bgi_cache_path(url, {"anon": False})
    rp_a = _local_bgi_cache_path(url, {"requester_pays": "project-a"})
    rp_b = _local_bgi_cache_path(url, {"requester_pays": "project-b"})
    assert anon != authed
    assert rp_a != rp_b
    assert anon != rp_a


def test_bgi_cache_key_identical_for_identical_storage_options():
    url = "gs://bucket/data.bgen.bgi"
    # Identical options (regardless of dict ordering) must produce the same key.
    a = _local_bgi_cache_path(url, {"anon": True, "requester_pays": "p"})
    b = _local_bgi_cache_path(url, {"requester_pays": "p", "anon": True})
    assert a == b


def test_bgi_cache_key_none_matches_empty_options():
    url = "gs://bucket/data.bgen.bgi"
    # No options must be equivalent to empty options (byte-identical key).
    assert _local_bgi_cache_path(url, None) == _local_bgi_cache_path(url, {})


def test_bgi_cache_discriminator_does_not_leak_secrets():
    # A secret token value must not appear verbatim in the discriminator.
    disc = _storage_options_discriminator({"token": "super-secret-credential", "anon": True})
    assert "super-secret-credential" not in disc


def test_bgi_cache_key_varies_with_secret_value():
    url = "gs://bucket/data.bgen.bgi"
    # Different credential values must NOT share a cache entry (no under-invalidation):
    # an index fetched under one token is not reused under another.
    a = _local_bgi_cache_path(url, {"token": "credential-a"})
    b = _local_bgi_cache_path(url, {"token": "credential-b"})
    assert a != b


def test_bgi_cache_key_varies_with_unlisted_option_value():
    url = "gs://bucket/data.bgen.bgi"
    # An unlisted but byte-affecting option (e.g. endpoint_url) must still
    # discriminate so the cache is not reused across different backends.
    a = _local_bgi_cache_path(url, {"endpoint_url": "https://a.example"})
    b = _local_bgi_cache_path(url, {"endpoint_url": "https://b.example"})
    assert a != b


def test_bgi_cache_discriminator_does_not_leak_unlisted_value():
    # An unlisted option's raw value must not appear verbatim (it is hashed).
    disc = _storage_options_discriminator({"endpoint_url": "https://private.internal.example"})
    assert "private.internal.example" not in disc


def test_bgi_cache_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    local = _local_bgi_cache_path("gs://bucket/data.bgen.bgi")
    assert os.path.dirname(local) == str(tmp_path)


def test_ensure_local_bgi_failed_download_leaves_no_partial(tmp_path, monkeypatch):
    """A mid-download failure must not cache a partial file at the final path."""
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()

    class _BoomFS:
        def info(self, path):
            return {"size": 13, "etag": "e1"}

        def get(self, src, dst):
            # Simulate a download that writes some bytes then fails partway.
            with open(dst, "wb") as fh:
                fh.write(b"partial-bytes")
            raise OSError("simulated mid-download failure")

    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: _BoomFS())

    url = "gs://bucket/data.bgen.bgi"
    final = remote._versioned_bgi_path(remote._local_bgi_cache_path(url), "size=13|etag=e1")
    with pytest.raises(RuntimeError, match="simulated mid-download failure"):
        remote.ensure_local_bgi(url, backend="fsspec")

    # The final cache path must not exist (no partial caching), and no leftover
    # temp files should remain in the cache dir.
    assert not os.path.exists(final)
    leftovers = [p for p in os.listdir(tmp_path) if p.startswith(".tmp-")]
    assert leftovers == []
    assert url + "\x00" not in "".join(remote.get_bgi_cache_info().keys())


def test_ensure_local_bgi_successful_download_is_atomic(tmp_path, monkeypatch):
    """A successful download lands at the final path via atomic replace."""
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()

    seen_targets = []

    class _OkFS:
        def info(self, path):
            return {"size": 11, "etag": "e1"}

        def get(self, src, dst):
            # The download target must be a temp file, never the final path.
            seen_targets.append(dst)
            with open(dst, "wb") as fh:
                fh.write(b"index-bytes")

    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: _OkFS())

    url = "gs://bucket/data.bgen.bgi"
    final = remote._versioned_bgi_path(remote._local_bgi_cache_path(url), "size=11|etag=e1")
    result = remote.ensure_local_bgi(url, backend="fsspec")

    assert result == final
    assert os.path.exists(final)
    with open(final, "rb") as fh:
        assert fh.read() == b"index-bytes"
    # fs.get wrote to a temp file, not directly to the final path.
    assert seen_targets and all(t != final for t in seen_targets)
    assert all(os.path.basename(t).startswith(".tmp-") for t in seen_targets)


def _fake_fs(info, payload):
    calls = []

    class FS:
        def info(self, path):
            return dict(info)

        def get(self, src, dst):
            calls.append(src)
            with open(dst, "wb") as fh:
                fh.write(payload)

    return FS(), calls


@pytest.mark.parametrize("legacy", [False, True])
def test_a_cached_index_from_another_version_is_fetched_again(tmp_path, monkeypatch, legacy):
    """An index replaced in the bucket since it was cached (or cached under the
    old unversioned name) is downloaded again, and the old copy removed; the
    next process reuses the new one after one metadata lookup."""
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()
    url = "gs://bucket/replaced.bgi"
    base = remote._local_bgi_cache_path(url)
    old = base if legacy else remote._versioned_bgi_path(base, "size=5|etag=old")
    with open(old, "wb") as fh:
        fh.write(b"stale")
    fs, calls = _fake_fs({"size": 5, "etag": "new"}, b"fresh")
    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: fs)

    path = remote.ensure_local_bgi(url, backend="fsspec")
    assert path == remote._versioned_bgi_path(base, "size=5|etag=new")
    assert calls == [url]
    with open(path, "rb") as fh:
        assert fh.read() == b"fresh"

    remote.clear_bgi_cache()
    assert remote.ensure_local_bgi(url, backend="fsspec") == path
    assert calls == [url]


def test_both_transports_agree_on_an_objects_identity():
    """obstore's head and gcsfs's info describe one GCS object the same way, so
    switching transport (a forked worker falls back to fsspec) reuses the cache."""
    from lazybgen.remote import _fsspec_fingerprint, object_fingerprint

    via_obstore = object_fingerprint(13, "1712345678901234", '"abc"')
    via_gcsfs = _fsspec_fingerprint({"size": 13, "generation": "1712345678901234", "etag": "CNbc"})
    assert via_obstore == via_gcsfs
    via_s3fs = _fsspec_fingerprint({"size": 13, "ETag": '"abc"'})
    assert via_s3fs == object_fingerprint(13, None, '"abc"')


def test_an_s3_null_version_does_not_hide_a_replacement():
    from lazybgen.remote import _fsspec_fingerprint

    before = _fsspec_fingerprint({"size": 13, "VersionId": "null", "ETag": '"a"'})
    after = _fsspec_fingerprint({"size": 13, "VersionId": "null", "ETag": '"b"'})
    assert before != after


def test_an_fsspec_download_of_an_object_replaced_meanwhile_is_not_published(tmp_path, monkeypatch):
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()
    infos = iter([{"size": 5, "etag": "a"}, {"size": 5, "etag": "b"}] * 3)

    class FS:
        def info(self, path):
            return next(infos)

        def get(self, src, dst):
            with open(dst, "wb") as fh:
                fh.write(b"bytes")

    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: FS())
    monkeypatch.setattr("time.sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="changed during the download"):
        remote.ensure_local_bgi("gs://bucket/moving.bgi", backend="fsspec")
    assert not [e for e in os.listdir(tmp_path) if e.endswith(".bgi")]


def test_a_recent_other_version_is_kept(tmp_path, monkeypatch):
    """Another job's just-published version may be about to be opened."""
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()
    url = "gs://bucket/two.bgi"
    base = remote._local_bgi_cache_path(url)
    recent = remote._versioned_bgi_path(base, "size=5|etag=other")
    old = remote._versioned_bgi_path(base, "size=5|etag=old")
    for path in (recent, old):
        with open(path, "wb") as fh:
            fh.write(b"x")
    os.utime(old, (1, 1))
    fs, _ = _fake_fs({"size": 5, "etag": "new"}, b"fresh")
    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: fs)
    remote.ensure_local_bgi(url, backend="fsspec")
    assert os.path.exists(recent) and not os.path.exists(old)


def test_a_long_session_sees_a_replaced_index(tmp_path, monkeypatch):
    """Past the recheck interval, the next open checks the bucket again."""
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()
    info = {"size": 5, "etag": "a"}

    class FS:
        def info(self, path):
            return dict(info)

        def get(self, src, dst):
            with open(dst, "wb") as fh:
                fh.write(info["etag"].encode() * 5)

    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: FS())
    url = "gs://bucket/live.bgi"
    first = remote.ensure_local_bgi(url, backend="fsspec")
    info["etag"] = "b"
    assert remote.ensure_local_bgi(url, backend="fsspec") == first  # within the interval
    monkeypatch.setattr(remote, "_BGI_RECHECK_SECONDS", 0.0)
    second = remote.ensure_local_bgi(url, backend="fsspec")
    assert second != first
    with open(second, "rb") as fh:
        assert fh.read() == b"bbbbb"


def test_a_cache_hit_marks_the_version_in_use(tmp_path, monkeypatch):
    import fsspec

    from lazybgen import remote

    monkeypatch.setenv("LAZYBGEN_BGI_CACHE_DIR", str(tmp_path))
    remote.clear_bgi_cache()
    url = "gs://bucket/used.bgi"
    path = remote._versioned_bgi_path(remote._local_bgi_cache_path(url), "size=5|etag=a")
    with open(path, "wb") as fh:
        fh.write(b"x")
    os.utime(path, (1, 1))
    fs, calls = _fake_fs({"size": 5, "etag": "a"}, b"x")
    monkeypatch.setattr(fsspec, "filesystem", lambda scheme, **kw: fs)
    assert remote.ensure_local_bgi(url, backend="fsspec") == path
    assert not calls and os.path.getmtime(path) > 1e9


def test_permanent_errors_include_gcsfs_forbidden_and_rustls_certificates():
    from lazybgen.remote import _is_permanent_error

    assert _is_permanent_error(OSError("Forbidden: bucket/file.bgen.bgi\nno access"))
    assert _is_permanent_error(RuntimeError("Generic error: InvalidCertificate(UnknownIssuer)"))
    assert not _is_permanent_error(OSError("Connection reset by peer"))


def test_a_long_index_name_keeps_the_cache_file_name_short():
    from lazybgen.remote import _local_bgi_cache_path, _versioned_bgi_path

    url = "gs://bucket/" + "x" * 240 + ".bgen.bgi"
    path = _versioned_bgi_path(_local_bgi_cache_path(url), "size=1;etag=a")
    assert len(os.path.basename(path).encode()) <= 255
    assert path.endswith(".bgen.bgi")
