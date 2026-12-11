"""Build a retrieval-only ChestX-Det training bank; no image/model downloads."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import urllib.request

REVISION = "d82eb07e66aae1423ba2502522bafaf10cdceb0d"
REMOTE_ROOT = f"/benchmarks/chestxdet/{REVISION}"
LABELS = {"Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule",
          "Effusion", "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule",
          "Pleural Thickening", "Pneumothorax"}
COLUMNS = ("image_path", "label", "region", "patient_id", "study_id", "reference", "source", "split",
           "image_id", "source_file_sha256", "findings_json", "identity_kind")


def _image_id(value: str) -> str:
    value = value.removeprefix("train/")
    if value.isdecimal():
        value += ".png"
    if re.fullmatch(r"[0-9]+\.png", value) is None:
        raise ValueError("Development IDs must be training image filenames")
    return value


def build_bank(annotations: list[dict], acquisition: dict, *, excluded_image_ids=(),
               data_mount="/xcortex/data", exclusions_supplied=False) -> tuple[list[dict], dict]:
    """Create CSV-compatible rows without executing the encoder or reading images.

    Acquisition SHA256 values describe source PNG files, not decoded pixels.
    The existing indexer/query also hashes decoded image content for exclusions.
    """
    if acquisition.get("revision") != REVISION or acquisition.get("remote_root") != REMOTE_ROOT:
        raise ValueError("Acquisition does not identify the pinned ChestX-Det release")
    if not PurePosixPath(data_mount).is_absolute() or ".." in PurePosixPath(data_mount).parts:
        raise ValueError("Data mount must be an absolute contained POSIX path")
    annotated = {}
    for record in annotations:
        name = _image_id(record["file_name"])
        if name in annotated or not isinstance(record["syms"], list) or not set(record["syms"]).issubset(LABELS):
            raise ValueError("Duplicate image or unknown finding label in annotations")
        annotated[name] = sorted(set(record["syms"]))
    files, seen_paths = {"train": {}, "test": {}}, set()
    for record in acquisition["files"]:
        raw = record["path"]
        path = PurePosixPath(raw)
        if raw in seen_paths or raw != path.as_posix() or ".." in path.parts:
            raise ValueError("Invalid or duplicate acquisition path")
        seen_paths.add(raw)
        if path.suffix != ".png":
            continue
        for split in files:
            prefix = f"{REMOTE_ROOT}/{split}/"
            if raw.startswith(prefix):
                name = raw.removeprefix(prefix)
                if name != _image_id(name) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
                    raise ValueError("Invalid image identity or acquisition checksum")
                files[split][name] = record
                break
        else:
            raise ValueError("PNG path escaped the pinned image roots")
    if set(annotated) != set(files["train"]):
        raise ValueError("Training annotations and acquired image inventory disagree")
    excluded = {_image_id(value) for value in excluded_image_ids}
    if not excluded.issubset(annotated):
        raise ValueError("Unknown development training image ID")
    dev_hashes = {files["train"][name]["sha256"] for name in excluded}
    test_hashes = {record["sha256"] for record in files["test"].values()}
    groups = {}
    for name in sorted(annotated):
        groups.setdefault(files["train"][name]["sha256"], []).append(name)
    rows, excluded_counts = [], {"development_or_same_file": 0, "heldout_same_file": 0,
                                "conflicting_duplicate_labels": 0, "duplicate_training_file": 0}
    for digest, names in groups.items():
        if digest in dev_hashes:
            excluded_counts["development_or_same_file"] += len(names)
            continue
        if digest in test_hashes:
            excluded_counts["heldout_same_file"] += len(names)
            continue
        if len({tuple(annotated[name]) for name in names}) > 1:
            excluded_counts["conflicting_duplicate_labels"] += len(names)
            continue
        name, findings = names[0], annotated[names[0]]
        excluded_counts["duplicate_training_file"] += len(names) - 1
        reference = ("Annotated findings in this other training image: " + "; ".join(findings) + "."
                     if findings else "No target findings were annotated in this training image; this is not a confirmed normal label.")
        rows.append({
            "image_path": str(PurePosixPath(data_mount).joinpath(REMOTE_ROOT.lstrip("/"), "train", name)),
            "label": "abnormal" if findings else "unspecified", "region": "chest", "patient_id": "",
            # This prevents the indexer's parent-directory fallback from collapsing every image.
            "study_id": f"chestxdet:image:{name}", "identity_kind": "image_proxy_not_clinical_study",
            "reference": reference, "source": f"ChestX-Det@{REVISION}", "split": "reference",
            "image_id": name, "source_file_sha256": digest,
            "findings_json": json.dumps(findings, separators=(",", ":")),
        })
    rows.sort(key=lambda row: row["image_id"])
    audit = {"dataset": "ChestX-Det", "revision": REVISION, "role": "retrieval_only",
             "encoder": "google/medsiglip-448", "training_images": len(annotated), "reference_images": len(rows),
             "annotated_positive_references": sum(row["label"] == "abnormal" for row in rows),
             "unspecified_references": sum(row["label"] == "unspecified" for row in rows),
             "reference_label_counts": {
                 label: sum(label in annotated[row["image_id"]] for row in rows)
                 for label in sorted(LABELS)
             },
             "development_image_ids": sorted(excluded), "development_exclusions_supplied": exclusions_supplied,
             "excluded": excluded_counts, "patient_identity_complete": False, "clinical_study_identity_complete": False,
             "identity_kind": "image_proxy_not_clinical_study", "deduplication": "source_file_sha256",
             "decoded_pixel_duplicate_audit": "not performed by this manifest generator",
             "embedding_index_built": False,
             "status": "development_excluded_manifest" if exclusions_supplied else "provisional_bank_plan"}
    return rows, audit


def load_annotations(path: Path, acquisition: dict) -> list[dict]:
    """Cache only the small pinned JSON if absent; never fetch image payloads."""
    expected = next(row for row in acquisition["source_metadata"] if row["name"] == "ChestX_Det_train.json")
    url = f"https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/{REVISION}/ChestX_Det_train.json"
    if expected["url"] != url:
        raise ValueError("Unexpected training metadata URL")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=30) as response:
            contents = response.read(expected["bytes"] + 1)
        if len(contents) != expected["bytes"] or hashlib.sha256(contents).hexdigest() != expected["sha256"]:
            raise ValueError("Training metadata download checksum mismatch")
        path.write_bytes(contents)
    contents = path.read_bytes()
    if len(contents) != expected["bytes"] or hashlib.sha256(contents).hexdigest() != expected["sha256"]:
        raise ValueError("Cached training metadata checksum mismatch")
    return json.loads(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", type=Path, default=Path("temp/chestxdet-modal/acquisition.json"))
    parser.add_argument("--annotations", type=Path, default=Path("temp/chestxdet-bank/ChestX_Det_train.json"))
    parser.add_argument("--exclude", type=Path, help="JSON list of development training filenames")
    parser.add_argument("--out", type=Path, default=Path("temp/chestxdet-bank/references.csv"))
    args = parser.parse_args()
    acquisition = json.loads(args.acquisition.read_text(encoding="utf-8"))
    annotations = load_annotations(args.annotations, acquisition)
    excluded = json.loads(args.exclude.read_text(encoding="utf-8")) if args.exclude else []
    rows, audit = build_bank(annotations, acquisition, excluded_image_ids=excluded, exclusions_supplied=args.exclude is not None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    audit["manifest_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    audit["annotations_sha256"] = hashlib.sha256(args.annotations.read_bytes()).hexdigest()
    args.out.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "reference_images": len(rows), "encoder_role": "retrieval_only"}))


if __name__ == "__main__":
    main()
