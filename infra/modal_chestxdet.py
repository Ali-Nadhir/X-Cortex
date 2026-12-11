"""Direct ChestX-Det acquisition on Modal; isolated account, CPU only, no inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xcortex.cloud.account import child_environment, require_account_environment, verify_workspace

WORK = ROOT / "temp" / "chestxdet-modal"
PYTHON = Path(r"D:\software\cond\envs\qwen\python.exe")
REVISION = "d82eb07e66aae1423ba2502522bafaf10cdceb0d"
DATA = "xcortex-research-data"
OUTPUT = "xcortex-research-output"


def acquisition_plan():
    """Official metadata bytes independently inspected on 17 November 2026."""
    metadata = [
        ("ChestX_Det_train.json", 2163730, "1de7dc214e1436e37868b0f035c1c000da3510ea86dac6621fe412d542eabd3c"),
        ("ChestX_Det_test.json", 430181, "c511a004504a137ba9e31968d5226f7f436ac08a2b6940d5f1b77f78855ba532"),
        ("README.md", 1919, "53080ec76dd38463348dc088f2c71092f31bab00facdc7f6dc888db48f0377f1"),
        ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
    ]
    return {
        "revision": REVISION, "remote_root": f"/benchmarks/chestxdet/{REVISION}",
        "metadata": [{"name": name, "bytes": size, "sha256": digest,
                      "url": f"https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/{REVISION}/{name}"}
                     for name, size, digest in metadata],
        "archives": [{"split": split, "bytes": size, "images": count,
                      "url": f"https://resource.deepwise.com/ChestX-Det/{split}_data.zip"}
                     for split, size, count in (("train", 1219964333, 3025), ("test", 222502111, 553))],
        "labels": ["Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule",
                   "Effusion", "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule",
                   "Pleural Thickening", "Pneumothorax"],
    }


def worker_body():
    """Return a self-contained serializable stdlib worker; imports stay in-body."""
    def worker(request, action, prior=None):
        import hashlib
        import http.client
        import importlib
        import json
        import os
        import re
        import stat
        import struct
        import time
        import urllib.request
        import urllib.error
        import zipfile
        from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
        from datetime import datetime, timezone
        from pathlib import Path, PurePosixPath
        from urllib.parse import urlsplit

        started = time.monotonic()
        deadline = started + 1140
        data_root = Path("/acquire/data").resolve(strict=True)
        relative = request["remote_root"].lstrip("/")
        if (re.fullmatch(r"[0-9a-f]{40}", request["revision"]) is None
                or relative != "benchmarks/chestxdet/" + request["revision"]):
            raise ValueError("Unexpected versioned dataset destination")
        destination = data_root / relative

        def time_left():
            if time.monotonic() > deadline:
                raise TimeoutError("Dataset acquisition time limit reached")

        def hash_file(path):
            if not path.resolve(strict=True).is_relative_to(data_root) or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Dataset file must be a contained regular file")
            before, digest, size = path.stat(), hashlib.sha256(), 0
            with path.open("rb") as stream:
                while chunk := stream.read(4 * 1024 * 1024):
                    time_left()
                    size += len(chunk)
                    digest.update(chunk)
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ino):
                raise ValueError("Dataset file changed during hashing")
            return {"bytes": size, "sha256": digest.hexdigest()}

        def image_header(path):
            with path.open("rb") as stream:
                header = stream.read(24)
            if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                raise ValueError("Referenced image is not a PNG")
            width, height = struct.unpack(">II", header[16:24])
            if not (0 < width <= 20000 and 0 < height <= 20000):
                raise ValueError("Invalid PNG dimensions")
            return {"width": width, "height": height}

        def inspect_existing(report):
            if report["revision"] != request["revision"] or report["remote_root"] != request["remote_root"]:
                raise ValueError("Existing dataset has different source identity")
            seen, targets = set(), []
            resolved_destination = destination.resolve(strict=True)
            for row in report["files"]:
                time_left()
                parsed = PurePosixPath(row["path"])
                if (not parsed.is_absolute() or ".." in parsed.parts or "\\" in row["path"]
                        or row["path"] != parsed.as_posix() or row["path"] in seen):
                    raise ValueError("Invalid dataset verification path")
                target = data_root.joinpath(*parsed.parts[1:])
                if not target.is_relative_to(destination):
                    raise ValueError("Dataset verification escaped selected version")
                seen.add(row["path"])
                targets.append((row, target))

            def check_file(entry):
                row, target = entry
                if not target.resolve(strict=True).is_relative_to(resolved_destination):
                    raise ValueError("Dataset verification escaped selected version")
                actual = hash_file(target)
                if any(actual[key] != row[key] for key in ("bytes", "sha256")):
                    raise ValueError("Stored dataset checksum mismatch")
                if target.suffix == ".png":
                    image_header(target)
                return actual["bytes"]

            print(json.dumps({"stage": "verification_paths_validated", "files": len(targets), "workers": 4}), flush=True)
            verified_bytes = 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                for completed, size in enumerate(pool.map(check_file, targets), 1):
                    verified_bytes += size
                    if completed % 256 == 0 or completed == len(targets):
                        print(json.dumps({"stage": "dataset_verification_progress", "verified_files": completed,
                                          "total_files": len(targets), "verified_bytes": verified_bytes}), flush=True)
            actual_paths = {
                "/" + destination.joinpath(os.path.relpath(directory, destination), name).relative_to(data_root).as_posix()
                for directory, _, names in os.walk(destination, followlinks=False)
                for name in names
            }
            if seen != actual_paths or len(seen) != report["total_files"]:
                raise ValueError("Stored dataset file coverage mismatch")
            return {**report, "state": "verified", "verified_files": len(seen),
                    "verified_at": datetime.now(timezone.utc).isoformat(),
                    "verification_elapsed_seconds": round(time.monotonic() - started, 3)}

        if action == "verify":
            if prior is None:
                raise ValueError("Independent verification requires acquisition receipt")
            return inspect_existing(prior)
        if action != "fetch":
            raise ValueError("Unsupported dataset operation")
        if destination.exists():
            manifest_path = destination / "manifest.json"
            if not manifest_path.is_file():
                raise FileExistsError("Unverified destination exists; refusing overwrite")
            old = json.loads(manifest_path.read_text())
            manifest_record = {"path": "/" + manifest_path.relative_to(data_root).as_posix(), **hash_file(manifest_path)}
            old["files"].append(manifest_record)
            old["total_files"] += 1
            old["total_bytes"] += manifest_record["bytes"]
            return inspect_existing(old)

        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.parent / (".staging-" + request["revision"] + "-ranges-v2")
        if staging.is_symlink():
            raise ValueError("Dataset staging must not be a symlink")
        staging.mkdir(exist_ok=True)
        staging_plan = staging / "transfer_plan.json"
        if staging_plan.exists():
            if (not stat.S_ISREG(staging_plan.lstat().st_mode)
                    or json.loads(staging_plan.read_text()) != request):
                raise ValueError("Existing staging does not match the pinned acquisition plan")
        elif any(staging.iterdir()):
            raise ValueError("Nonempty staging has no pinned acquisition plan")
        else:
            staging_plan.write_text(json.dumps(request, indent=2) + "\n")
        metadata_root, image_counts, archives = staging / "metadata", {}, []
        metadata_root.mkdir(exist_ok=True)

        class AllowedRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, url):
                parsed = urlsplit(url)
                if parsed.scheme != "https" or parsed.hostname not in {"resource.deepwise.com", "raw.githubusercontent.com"}:
                    raise ValueError("Unexpected acquisition redirect")
                return super().redirect_request(req, fp, code, msg, headers, url)

        opener = urllib.request.build_opener(AllowedRedirect())

        def download_archive(item, target):
            """Four bounded range buffers; only this thread writes the file."""
            block = 8 * 1024 * 1024
            all_ranges = [(start, min(start + block, item["bytes"]) - 1)
                          for start in range(0, item["bytes"], block)]
            ledger_path = target.with_suffix(target.suffix + ".blocks.json")
            source = {"url": item["url"], "bytes": item["bytes"], "block_bytes": block}
            ledger = {**source, "blocks": {}}
            if ledger_path.exists():
                if not stat.S_ISREG(ledger_path.lstat().st_mode):
                    raise ValueError("Archive ledger must be a regular file")
                ledger = json.loads(ledger_path.read_text())
                if any(ledger.get(key) != value for key, value in source.items()):
                    raise ValueError("Archive ledger source identity mismatch")
            if target.exists():
                if not stat.S_ISREG(target.lstat().st_mode):
                    raise ValueError("Staging archive must be a regular file")
                if target.stat().st_size != item["bytes"]:
                    ledger["blocks"] = {}
                    with target.open("wb") as stream:
                        stream.truncate(item["bytes"])
            else:
                ledger["blocks"] = {}
                with target.open("xb") as stream:
                    stream.truncate(item["bytes"])

            # A durable ledger is a hint, never proof: rehash every claimed block.
            valid = {}
            with target.open("rb") as existing:
                for start, end in all_ranges:
                    time_left()
                    entry = ledger["blocks"].get(str(start))
                    if not isinstance(entry, dict) or entry.get("end") != end:
                        continue
                    existing.seek(start)
                    payload = existing.read(end - start + 1)
                    if len(payload) == end - start + 1 and hashlib.sha256(payload).hexdigest() == entry.get("sha256"):
                        valid[str(start)] = entry
            ledger["blocks"] = valid
            ranges = iter((start, end) for start, end in all_ranges if str(start) not in valid)

            def persist_ledger():
                partial = ledger_path.with_suffix(ledger_path.suffix + ".partial")
                with partial.open("w") as stream:
                    json.dump(ledger, stream, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(partial, ledger_path)

            persist_ledger()
            reused = sum(entry["end"] - int(start) + 1 for start, entry in valid.items())
            if reused:
                print(json.dumps({"stage": "archive_ranges_reused", "asset": target.name,
                                  "verified_reused_bytes": reused, "verified_blocks": len(valid)}), flush=True)

            def fetch_range(bounds):
                start, end = bounds
                for attempt in range(3):
                    time_left()
                    req = urllib.request.Request(item["url"], headers={
                        "User-Agent": "xcortex-research-acquisition", "Range": f"bytes={start}-{end}"})
                    try:
                        with opener.open(req, timeout=45) as response:
                            actual_range = response.headers.get("Content-Range")
                            status = response.status
                            if (status != 206
                                    or actual_range != f"bytes {start}-{end}/{item['bytes']}"
                                    or (response.headers.get("Content-Length") is not None
                                        and int(response.headers["Content-Length"]) != end - start + 1)):
                                print(json.dumps({"stage": "archive_range_response_rejected", "asset": target.name,
                                                  "start": start, "end": end, "status": status,
                                                  "content_range": actual_range if actual_range and re.fullmatch(
                                                      r"bytes [0-9]+-[0-9]+/[0-9]+", actual_range) else "missing_or_invalid",
                                                  "attempt": attempt + 1}), flush=True)
                                raise ValueError("Archive server returned an invalid byte range")
                            payload = response.read(end - start + 2)
                            if len(payload) != end - start + 1:
                                print(json.dumps({"stage": "archive_range_body_rejected", "asset": target.name,
                                                  "start": start, "end": end, "received_bytes": len(payload),
                                                  "expected_bytes": end - start + 1, "attempt": attempt + 1}), flush=True)
                                raise ValueError("Archive range has an unexpected byte count")
                            return start, payload
                    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.IncompleteRead) as exc:
                        print(json.dumps({"stage": "archive_range_retry", "asset": target.name,
                                          "start": start, "end": end, "attempt": attempt + 1,
                                          "error_type": type(exc).__name__}), flush=True)
                        if attempt == 2:
                            raise
                        time.sleep(0.5 * (attempt + 1))
                raise RuntimeError("Archive range retry state is invalid")

            completed = checkpoint_bytes = reused
            next_report = ((completed // (64 * 1024 * 1024)) + 1) * (64 * 1024 * 1024)
            with ThreadPoolExecutor(max_workers=4) as pool:
                output = target.open("r+b")
                pending = set()
                def fill():
                    while len(pending) < 4:
                        bounds = next(ranges, None)
                        if bounds is None:
                            break
                        pending.add(pool.submit(fetch_range, bounds))
                try:
                    fill()
                    while pending:
                        time_left()
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        while done:
                            future = done.pop()
                            start, payload = future.result()
                            output.seek(start)
                            output.write(payload)
                            output.flush()
                            os.fsync(output.fileno())
                            ledger["blocks"][str(start)] = {"end": start + len(payload) - 1,
                                                            "sha256": hashlib.sha256(payload).hexdigest()}
                            persist_ledger()
                            completed += len(payload)
                            del payload, future
                        if completed >= next_report or completed == item["bytes"]:
                            print(json.dumps({"stage": "archive_range_progress", "asset": target.name,
                                              "downloaded_bytes": completed, "expected_bytes": item["bytes"]}), flush=True)
                            next_report = ((completed // (64 * 1024 * 1024)) + 1) * (64 * 1024 * 1024)
                        if completed - checkpoint_bytes >= 64 * 1024 * 1024 or completed == item["bytes"]:
                            output.close()
                            importlib.import_module("modal").Volume.from_name(
                                "xcortex-research-data", environment_name="xcortex-research", create_if_missing=False, version=2,
                            ).commit()
                            checkpoint_bytes = completed
                            output = target.open("r+b")
                        fill()
                finally:
                    output.close()
            if completed != item["bytes"]:
                raise ValueError("Archive download is incomplete")
            return hash_file(target)

        def download(item, target):
            url = urlsplit(item["url"])
            if (url.scheme != "https" or url.hostname not in {"resource.deepwise.com", "raw.githubusercontent.com"}
                    or url.username or url.password or url.query or url.fragment):
                raise ValueError("Unexpected acquisition URL")
            digest, size = hashlib.sha256(), 0
            req = urllib.request.Request(item["url"], headers={"User-Agent": "xcortex-research-acquisition"})
            print(json.dumps({"stage": "fetching_public_asset", "asset": target.name,
                              "expected_bytes": item["bytes"]}), flush=True)
            try:
                if target.suffix == ".zip":
                    record = download_archive(item, target)
                    print(json.dumps({"stage": "public_asset_fetched", "asset": target.name, **record}), flush=True)
                    return record
                if target.exists():
                    actual = hash_file(target)
                    if actual["bytes"] == item["bytes"] and actual["sha256"] == item["sha256"]:
                        return actual
                    # Only verified staging metadata may be replaced; never a published dataset.
                    if not target.resolve(strict=True).is_relative_to(staging.resolve(strict=True)):
                        raise ValueError("Metadata replacement escaped staging")
                    target.unlink()
                with opener.open(req, timeout=45) as response, target.open("xb") as output:
                    declared = response.headers.get("Content-Length")
                    if declared is not None and int(declared) != item["bytes"]:
                        raise ValueError("Source size changed from inspected release")
                    while chunk := response.read(4 * 1024 * 1024):
                        time_left()
                        size += len(chunk)
                        if size > item["bytes"]:
                            raise ValueError("Download exceeds expected size")
                        digest.update(chunk)
                        output.write(chunk)
            except Exception as exc:
                reason = getattr(exc, "reason", None)
                details = f"{target.name}:{type(exc).__name__}:{type(reason).__name__}:{getattr(reason, 'errno', None)}"
                raise RuntimeError("XCORTEX_PUBLIC_FETCH:" + details) from None
            if size != item["bytes"] or ("sha256" in item and digest.hexdigest() != item["sha256"]):
                raise ValueError("Source size or pinned metadata checksum mismatch")
            print(json.dumps({"stage": "public_asset_fetched", "asset": target.name, "bytes": size}), flush=True)
            return {"bytes": size, "sha256": digest.hexdigest()}

        for item in request["metadata"]:
            if item["name"] not in {"ChestX_Det_train.json", "ChestX_Det_test.json", "README.md", "LICENSE"}:
                raise ValueError("Unexpected metadata filename")
            download(item, metadata_root / item["name"])
        for archive_spec in request["archives"]:
            time_left()
            split = archive_spec["split"]
            if split not in {"train", "test"}:
                raise ValueError("Unexpected dataset split")
            annotations = json.loads((metadata_root / f"ChestX_Det_{split}.json").read_text())
            expected = {row["file_name"] for row in annotations}
            if len(expected) != len(annotations) or len(expected) != archive_spec["images"]:
                raise ValueError("Annotation image count or uniqueness mismatch")
            for row in annotations:
                if (not re.fullmatch(r"[0-9]+\.png", row["file_name"])
                        or not set(row["syms"]).issubset(set(request["labels"]))
                        or len(row["syms"]) != len(row["boxes"]) or len(row["syms"]) != len(row["polygons"])):
                    raise ValueError("Unsupported annotation schema")
            archive_path = staging / f"{split}_data.zip"
            archive_record = download(archive_spec, archive_path)
            archives.append({"split": split, "source_url": archive_spec["url"], **archive_record,
                             "checksum_status": "observed SHA256; publisher checksum unavailable"})
            target_root = staging / split
            target_root.mkdir(exist_ok=True)
            print(json.dumps({"stage": "extracting_public_archive", "split": split}), flush=True)
            found, names, expanded = set(), set(), 0
            with zipfile.ZipFile(archive_path) as archive:
                if len(archive.infolist()) > 20000:
                    raise ValueError("Archive member count exceeds limit")
                for member in archive.infolist():
                    time_left()
                    path = PurePosixPath(member.filename)
                    mode = member.external_attr >> 16
                    if (path.is_absolute() or ".." in path.parts or "\\" in member.filename or "\x00" in member.filename
                            or member.filename in names or stat.S_ISLNK(mode) or member.flag_bits & 1):
                        raise ValueError("Unsafe or duplicate archive member")
                    names.add(member.filename)
                    if member.is_dir():
                        continue
                    expanded += member.file_size
                    if expanded > 8 * 1024**3 or member.file_size > 64 * 1024**2:
                        raise ValueError("Archive expansion exceeds limit")
                    if path.name == ".DS_Store" or path.parts[0] == "__MACOSX":
                        with archive.open(member) as source:
                            while source.read(1024 * 1024):
                                time_left()
                        continue
                    if path.name not in expected or path.name in found:
                        raise ValueError("Unexpected or duplicate archive image")
                    found.add(path.name)
                    target = target_root / path.name
                    if target.is_symlink() or (target.exists() and not stat.S_ISREG(target.lstat().st_mode)):
                        raise ValueError("Staging image must be a regular file")
                    with archive.open(member) as source, target.open("wb") as output:
                        while chunk := source.read(1024 * 1024):
                            time_left()
                            output.write(chunk)
                    image_header(target)
                if found != expected:
                    raise ValueError("Archive does not contain every referenced image")
            image_counts[split] = len(found)
            print(json.dumps({"stage": "archive_extracted", "split": split, "images": len(found)}), flush=True)

        rows = []
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                suffix = path.relative_to(staging).as_posix()
                row = {"path": request["remote_root"] + "/" + suffix, **hash_file(path)}
                if path.suffix == ".png":
                    row.update(image_header(path))
                rows.append(row)
        report = {"state": "acquired", "dataset": "ChestX-Det", "revision": request["revision"],
                  "remote_root": request["remote_root"], "image_counts": image_counts,
                  "source_metadata": request["metadata"], "source_archives": archives,
                  "files": rows, "total_files": len(rows), "gpu_functions_started": 0,
                  "acquired_at": datetime.now(timezone.utc).isoformat()}
        report["total_bytes"] = sum(row["bytes"] for row in rows)
        report["image_bytes"] = sum(row["bytes"] for row in rows if row["path"].endswith(".png"))
        report["archive_bytes"] = sum(row["bytes"] for row in archives)
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(json.dumps(report, indent=2) + "\n")
        manifest_record = {"path": request["remote_root"] + "/manifest.json", **hash_file(manifest_path)}
        if destination.exists():
            raise FileExistsError("Dataset destination appeared; refusing overwrite")
        os.rename(staging, destination)
        report["files"].append(manifest_record)
        report["total_files"] += 1
        report["total_bytes"] += manifest_record["bytes"]
        importlib.import_module("modal").Volume.from_name(
            "xcortex-research-data", environment_name="xcortex-research", create_if_missing=False, version=2,
        ).commit()
        return report
    return worker


def run_on_modal(sdk, plan, *, action="fetch", prior=None):
    volume = sdk.Volume.from_name(DATA, environment_name="xcortex-research", create_if_missing=False, version=2)
    volume.hydrate()
    mounted = volume.with_mount_options(read_only=True) if action == "verify" else volume
    app = sdk.App("xcortex-chestxdet-acquisition", include_source=False)
    function = app.function(
        image=sdk.Image.debian_slim(python_version="3.10"), volumes={"/acquire/data": mounted},
        gpu=None, cpu=1, memory=1024, timeout=1200, min_containers=0, max_containers=1,
        region="ap-southeast" if action == "fetch" else None,
        scaledown_window=2, retries=0, single_use_containers=True, serialized=True, include_source=False,
    )(worker_body())
    with app.run(environment_name="xcortex-research", detach=False):
        return function.remote(plan, action, prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "fetch", "verify"])
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    plan = acquisition_plan()
    if args.action == "plan":
        (WORK / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps({"stage": "plan_ready", "revision": REVISION, "remote_root": plan["remote_root"]}), flush=True)
        return 0
    if not args.child:
        return subprocess.run([str(PYTHON), str(Path(__file__).resolve()), args.action, "--child"], cwd=ROOT,
                              env=child_environment(root=ROOT, research_environment=True), timeout=2700).returncode
    try:
        require_account_environment()
        sdk = importlib.import_module("modal")
        identity = verify_workspace(sdk)
        print(json.dumps({"stage": "identity_verified", **identity}), flush=True)
        if args.action == "fetch":
            print(json.dumps({"stage": "downloading_on_modal", "gpu_functions_started": 0}), flush=True)
            report = run_on_modal(sdk, plan)
            (WORK / "acquisition.json").write_text(json.dumps(report, indent=2) + "\n")
        else:
            report = json.loads((WORK / "acquisition.json").read_text())
        print(json.dumps({"stage": "independent_readonly_verification", "files": report["total_files"]}), flush=True)
        verified = run_on_modal(sdk, plan, action="verify", prior=report)
        expected = {(row["path"], row["bytes"], row["sha256"]) for row in report["files"]}
        actual = {(row["path"], row["bytes"], row["sha256"]) for row in verified["files"]}
        if expected != actual or verified["verified_files"] != len(expected) or verified["state"] != "verified":
            raise ValueError("Independent dataset verification mismatch")
        receipt = WORK / "verification.json"
        receipt.write_text(json.dumps({**verified, **identity, "environment": "xcortex-research"}, indent=2) + "\n")
        output = sdk.Volume.from_name(OUTPUT, environment_name="xcortex-research", create_if_missing=False, version=2)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        remote_receipt = f"/transfers/chestxdet-{REVISION}-{timestamp}.json"
        with output.batch_upload(force=False) as upload:
            upload.put_file(receipt, remote_receipt)
        digest = hashlib.sha256()
        for chunk in output.read_file(remote_receipt):
            digest.update(chunk)
        receipt_hash = hashlib.sha256(receipt.read_bytes()).hexdigest()
        if digest.hexdigest() != receipt_hash:
            raise ValueError("Dataset receipt readback mismatch")
        final = {**verified, **identity, "environment": "xcortex-research", "state": "complete",
                 "receipt_path": remote_receipt, "receipt_sha256": receipt_hash}
        receipt.write_text(json.dumps(final, indent=2) + "\n")
        print(json.dumps({"stage": "complete", "images": verified["image_counts"], "verified_files": verified["verified_files"],
                          "remote_root": plan["remote_root"], "receipt_path": remote_receipt, "gpu_functions_started": 0}), flush=True)
        return 0
    except Exception as exc:
        failure = {"stage": "stopped", "error_type": type(exc).__name__}
        public_failure = re.search(r"XCORTEX_PUBLIC_FETCH:([A-Za-z0-9_.-]+):([A-Za-z0-9_]+):([A-Za-z0-9_]+):(-?[0-9]+|None)", str(exc))
        if public_failure:
            failure.update(zip(("asset", "public_error_type", "reason_type", "errno"), public_failure.groups()))
        (WORK / "error.json").write_text(json.dumps(failure) + "\n")
        print(json.dumps(failure), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
