"""Bounded, read-only CPU hashing of uploaded assets; no inference dependencies."""
from __future__ import annotations

from pathlib import PurePosixPath
import re


_MOUNTS = {
    "xcortex-research-weights": "/verify/weights",
    "xcortex-research-data": "/verify/data",
}


def _request_entries(manifest: dict) -> list[dict]:
    """Pass only remote asset identities, never local paths or credentials."""
    entries = []
    seen = set()
    for source in manifest["files"]:
        volume = source["volume"]
        path = source["remote_path"]
        if not isinstance(path, str):
            raise ValueError("Invalid verification path")
        parsed = PurePosixPath(path)
        if (volume not in _MOUNTS or parsed.anchor != "/" or path != parsed.as_posix()
                or len(parsed.parts) < 2 or ".." in parsed.parts or "\\" in path
                or "\x00" in path or (volume, path) in seen):
            raise ValueError("Unauthorized or duplicate verification path")
        size = source["bytes"]
        digest = source["sha256"]
        if (type(size) is not int or size < 0 or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
            raise ValueError("Invalid expected verification digest or size")
        seen.add((volume, path))
        entries.append({"volume": volume, "path": path, "bytes": size, "sha256": digest})
    if (not entries or len(entries) != manifest["total_files"]
            or sum(item["bytes"] for item in entries) != manifest["total_bytes"]):
        raise ValueError("Verification manifest totals mismatch")
    return entries


def _validate_records(entries: list[dict], records) -> list[dict]:
    expected = {(item["volume"], item["path"]): item for item in entries}
    if not isinstance(records, list) or len(records) != len(expected):
        raise ValueError("Remote verification coverage mismatch")
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Malformed remote verification record")
        key = (record.get("volume"), record.get("path"))
        source = expected.get(key)
        if (source is None or key in seen or type(record.get("bytes")) is not int
                or record["bytes"] != source["bytes"] or record.get("sha256") != source["sha256"]
                or not isinstance(record.get("verified_at"), str) or not record["verified_at"]):
            raise ValueError("Remote verification digest, size or identity mismatch")
        seen.add(key)
    return records


def verify_on_cpu(sdk, volumes: dict, manifest: dict) -> list[dict]:
    """Run one ephemeral CPU verifier after the caller verifies account identity.

    The serialized function has no closure, project imports, credential objects,
    local directory mounts or inference packages. Its two inputs are read-only.
    """
    entries = _request_entries(manifest)

    def hash_uploaded_files(items):
        import hashlib
        import re
        import stat
        import time
        from datetime import datetime, timezone
        from pathlib import Path, PurePosixPath

        mounts = {
            "xcortex-research-weights": Path("/verify/weights"),
            "xcortex-research-data": Path("/verify/data"),
        }
        deadline = time.monotonic() + 570
        records = []
        seen = set()
        for item in items:
            volume, path = item["volume"], item["path"]
            parsed = PurePosixPath(path)
            if (volume not in mounts or parsed.anchor != "/" or path != parsed.as_posix()
                    or len(parsed.parts) < 2 or ".." in parsed.parts or "\\" in path
                    or "\x00" in path or (volume, path) in seen
                    or type(item["bytes"]) is not int or item["bytes"] < 0
                    or not isinstance(item["sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None):
                raise ValueError("Unauthorized remote verification input")
            seen.add((volume, path))
            root = mounts[volume].resolve(strict=True)
            target = root.joinpath(*parsed.parts[1:])
            resolved = target.resolve(strict=True)
            if not resolved.is_relative_to(root) or not stat.S_ISREG(target.lstat().st_mode):
                raise ValueError("Verification target must be a contained regular file")
            before = target.stat()
            if before.st_size != item["bytes"]:
                raise ValueError("Remote verification size mismatch")
            digest = hashlib.sha256()
            size = 0
            with target.open("rb") as stream:
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError("CPU storage verification time limit reached")
                    chunk = stream.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    digest.update(chunk)
            after = target.stat()
            if ((before.st_size, before.st_mtime_ns, before.st_ino)
                    != (after.st_size, after.st_mtime_ns, after.st_ino)):
                raise ValueError("Remote verification source changed")
            actual = digest.hexdigest()
            if size != item["bytes"] or actual != item["sha256"]:
                raise ValueError("Remote verification checksum mismatch")
            records.append({"volume": volume, "path": path, "bytes": size, "sha256": actual,
                            "verified_at": datetime.now(timezone.utc).isoformat()})
        return records

    mounts = {path: volumes[name].with_mount_options(read_only=True) for name, path in _MOUNTS.items()}
    app = sdk.App("xcortex-storage-verification", include_source=False)
    verifier = app.function(
        image=sdk.Image.debian_slim(python_version="3.10"),
        volumes=mounts, gpu=None, cpu=1, memory=512, timeout=600,
        min_containers=0, max_containers=1, scaledown_window=2,
        retries=0, single_use_containers=True, serialized=True, include_source=False,
    )(hash_uploaded_files)
    with app.run(environment_name="xcortex-research", detach=False):
        records = verifier.remote(entries)
    return _validate_records(entries, records)
