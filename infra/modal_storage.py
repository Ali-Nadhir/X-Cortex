"""Second-account storage transfer and SHA256 verification; no GPU or inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace, RESEARCH_ENVIRONMENT

PYTHON = Path(r"D:\software\cond\envs\qwen\python.exe")
VOLUMES = ("xcortex-research-weights", "xcortex-research-data", "xcortex-research-output")
WORK = ROOT / "temp" / "modal-storage"


def emit(stage: str, **values):
    print(json.dumps({"stage": stage, **values}), flush=True)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def storage(sdk, *, create=False):
    if create:
        if not any(item.name == RESEARCH_ENVIRONMENT for item in sdk.Environment.objects.list()):
            sdk.Environment.objects.create(RESEARCH_ENVIRONMENT)
        for name in VOLUMES:
            sdk.Volume.objects.create(name, version=2, allow_existing=True, environment_name=RESEARCH_ENVIRONMENT)
    volumes = {}
    for name in VOLUMES:
        volume = sdk.Volume.from_name(name, environment_name=RESEARCH_ENVIRONMENT, create_if_missing=False, version=2)
        volume.hydrate()
        volumes[name] = volume
    return volumes


def validate_manifest(manifest):
    seen = set()
    for item in manifest["files"]:
        remote = PurePosixPath(item["remote_path"])
        source = (ROOT / item["local_path"]).resolve()
        if (item["volume"] not in VOLUMES[:2] or not remote.is_absolute() or ".." in remote.parts
                or not source.is_relative_to(ROOT) or source.is_symlink()
                or any(part in {".secrets", ".cache", ".git", "offload"} for part in source.parts)):
            raise ValueError("Manifest contains an unauthorized asset path")
        if source.name.startswith(".env") or source.suffix in {".toml", ".key", ".pem"}:
            raise ValueError("Credential/config files are not transfer assets")
        stat = source.stat()
        if stat.st_size != item["bytes"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise ValueError("Local asset changed since its checksums were prepared")
        key = item["volume"], item["remote_path"]
        if key in seen:
            raise ValueError("Duplicate destination in asset manifest")
        seen.add(key)
    if len(seen) != manifest["total_files"]:
        raise ValueError("Asset manifest count mismatch")


def remote_digest(volume, item, deadline):
    digest = hashlib.sha256()
    size = 0
    for chunk in volume.read_file(item["remote_path"]):
        if time.monotonic() > deadline:
            raise TimeoutError("Storage verification time limit reached")
        digest.update(chunk)
        size += len(chunk)
    if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
        raise ValueError("Uploaded content checksum mismatch")
    return {"volume": item["volume"], "path": item["remote_path"], "bytes": size,
            "sha256": digest.hexdigest(), "verified_at": datetime.now(timezone.utc).isoformat()}


def transfer(volumes, manifest, *, verify_only=False, cpu_verifier=None):
    validate_manifest(manifest)
    deadline = time.monotonic() + 7200
    records = {}
    inventories = {name: {"/" + entry.path.lstrip("/"): entry for entry in volume.iterdir("/", recursive=True)}
                   for name, volume in volumes.items() if name != VOLUMES[2]}
    progress = {"state": "running", "total_files": manifest["total_files"], "total_bytes": manifest["total_bytes"],
                "available_files": 0, "verified_files": 0, "verified_bytes": 0, "gpu_functions_started": 0,
                "cpu_verification_functions_started": 0}
    write_json(WORK / "progress.json", progress)

    def record(item, result):
        stat = (ROOT / item["local_path"]).stat()
        if stat.st_size != item["bytes"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise ValueError("Source changed during transfer")
        key = item["volume"] + ":" + item["remote_path"]
        records[key] = result
        progress["verified_files"] = len(records)
        progress["verified_bytes"] = sum(row["bytes"] for row in records.values())
        write_json(WORK / "progress.json", progress)
        write_json(WORK / "verified-files.json", list(records.values()))

    # Large files separately for bounded memory and readable transfer progress.
    items = sorted(manifest["files"], key=lambda row: (-row["bytes"], row["remote_path"]))
    for name in VOLUMES[:2]:
        candidates = [item for item in items if item["volume"] == name]
        batches = []
        small = []
        for item in candidates:
            if item["bytes"] >= 64 * 1024**2:
                batches.append([item])
            else:
                small.append(item)
        batches.extend(small[index:index + 64] for index in range(0, len(small), 64))
        for batch in batches:
            if time.monotonic() > deadline:
                raise TimeoutError("Storage transfer time limit reached")
            missing = [item for item in batch if item["remote_path"] not in inventories[name]]
            if missing and verify_only:
                raise FileNotFoundError("Planned asset is absent from the remote volume")
            for item in batch:
                existing = inventories[name].get(item["remote_path"])
                if existing and existing.size != item["bytes"]:
                    raise ValueError("Existing remote asset has a different size; refusing overwrite")
            if missing:
                emit("uploading", volume=name, files=len(missing), bytes=sum(item["bytes"] for item in missing),
                     path=missing[0]["remote_path"] if len(missing) == 1 else "batch")
                with volumes[name].batch_upload(force=False) as uploader:
                    for item in missing:
                        uploader.put_file(ROOT / item["local_path"], item["remote_path"])
            progress["available_files"] += len(batch)
            write_json(WORK / "progress.json", progress)
            if cpu_verifier is not None:
                emit("available", **progress)
                continue
            emit("verifying", volume=name, files=len(batch), bytes=sum(item["bytes"] for item in batch))
            with ThreadPoolExecutor(max_workers=1 if len(batch) == 1 else 4) as pool:
                pending = {pool.submit(remote_digest, volumes[name], item, deadline): item for item in batch}
                for future in as_completed(pending):
                    item = pending[future]
                    record(item, future.result())
            emit("verified", **progress)
    if cpu_verifier is not None:
        emit("verifying_on_cpu", files=manifest["total_files"], bytes=manifest["total_bytes"])
        progress["cpu_verification_functions_started"] = 1
        write_json(WORK / "progress.json", progress)
        results = cpu_verifier(volumes, manifest)
        expected = {(row["volume"], row["remote_path"]): row for row in manifest["files"]}
        if len(results) != len(expected):
            raise ValueError("CPU verification result count mismatch")
        seen = set()
        for result in results:
            key = result["volume"], result["path"]
            item = expected.get(key)
            if key in seen or item is None or result["bytes"] != item["bytes"] or result["sha256"] != item["sha256"]:
                raise ValueError("CPU verification coverage or checksum mismatch")
            seen.add(key)
            record(item, result)
    progress["state"] = "files_verified"
    progress["verification"] = (
        "all stored files hashed by a bounded CPU verifier with read-only mounts and compared with local SHA256 and byte counts"
        if cpu_verifier is not None else
        "all planned files streamed from Modal and compared with local SHA256 and byte counts"
    )
    progress["workspace"] = "ali-nadhir1999"
    progress["environment"] = RESEARCH_ENVIRONMENT
    progress["volume_names"] = list(VOLUMES)
    progress["files"] = list(records.values())
    result_path = WORK / "verification.json"
    write_json(result_path, progress)
    # Persist an independent transfer receipt in the output volume too.
    receipt_path = "/transfers/" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    with volumes[VOLUMES[2]].batch_upload(force=False) as uploader:
        uploader.put_file(result_path, receipt_path)
    receipt = {"volume": VOLUMES[2], "remote_path": receipt_path, "bytes": result_path.stat().st_size,
               "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()}
    remote_digest(volumes[VOLUMES[2]], receipt, deadline)
    progress["state"] = "complete"
    progress["receipt_path"] = receipt_path
    progress["receipt_sha256"] = receipt["sha256"]
    write_json(result_path, progress)
    write_json(WORK / "progress.json", {key: value for key, value in progress.items() if key != "files"})
    emit("complete", verified_files=len(records), verified_bytes=progress["verified_bytes"], receipt_path=receipt_path,
         gpu_functions_started=0, cpu_verification_functions_started=progress["cpu_verification_functions_started"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "upload", "verify", "fetch-public"])
    parser.add_argument("--manifest", default="temp/modal-storage/assets.json")
    parser.add_argument("--verification", choices=["cpu", "readback"], default="cpu")
    parser.add_argument("--uploader-stopped", action="store_true")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if not args.child:
        env = child_environment(root=ROOT, research_environment=True)
        return subprocess.run([str(PYTHON), str(Path(__file__).resolve()), args.action, "--manifest", args.manifest,
                               "--verification", args.verification, "--child",
                               *(["--uploader-stopped"] if args.uploader_stopped else [])],
                              cwd=ROOT, env=env, timeout=7500).returncode
    try:
        require_account_environment()
        sdk = importlib.import_module("modal")
        emit("identity_verified", **verify_workspace(sdk))
        volumes = storage(sdk, create=args.action == "init")
        if args.action == "init":
            report = {"workspace": "ali-nadhir1999", "environment": RESEARCH_ENVIRONMENT,
                      "volumes": {name: volume.object_id for name, volume in volumes.items()}, "gpu_functions_started": 0}
            write_json(WORK / "storage.json", report)
            emit("storage_ready", **report)
        else:
            manifest = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
            if args.action == "fetch-public":
                from modal_storage_fetch import fetch_public_on_cpu
                report = fetch_public_on_cpu(sdk, volumes, manifest, uploader_stopped=args.uploader_stopped)
                write_json(WORK / "public-fetch.json", report)
                emit("public_fetch_finished", downloaded_files=report["downloaded_files"], failed_files=report["failed_files"],
                     gpu_functions_started=0)
                return 0
            verifier = None
            if args.verification == "cpu":
                from modal_storage_hash import verify_on_cpu
                verifier = lambda mounted_volumes, plan: verify_on_cpu(sdk, mounted_volumes, plan)
            transfer(volumes, manifest, verify_only=args.action == "verify", cpu_verifier=verifier)
    except Exception as exc:
        # Do not print SDK request URLs, auth configuration or raw exceptions.
        write_json(WORK / "error.json", {"action": args.action, "error_type": type(exc).__name__})
        emit("stopped", error_type=type(exc).__name__, action=args.action)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
