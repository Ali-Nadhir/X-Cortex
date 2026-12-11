"""Local, allowlisted preparation of research-volume assets; no Modal client.

The complete pinned figure archive is extracted only into project scratch.
No credentials, model caches, source datasets, or existing pilot images are
modified, and no answer contents are printed or added to generated prompts.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from typing import Any
import zipfile

WEIGHTS_VOLUME = "xcortex-research-weights"
DATA_VOLUME = "xcortex-research-data"
OUTPUT_VOLUME = "xcortex-research-output"
ARCHIVE_BYTES = 822_949_819
ARCHIVE_SHA256 = "8d5ac156c267046aadf54f20d961896c6e73d31ec59b8f635d1b208fa1444226"
DETECTOR_FILENAME = "nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
HF_DIRECTORIES = ("google__medgemma-1.5-4b-it", "google__medsiglip-448")
HF_FILES = {
    "added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json",
    "model.safetensors.index.json", "preprocessor_config.json", "processor_config.json",
    "README.md", "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json",
    "tokenizer.model", "spiece.model", "LICENSE", "LICENSE.txt",
}
_TENSOR = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors\Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_image_name(value: str) -> str:
    if (not isinstance(value, str) or not value or value != value.strip()
            or "\\" in value or ":" in value or "\0" in value):
        raise ValueError("Image members require portable relative paths")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts) or PurePosixPath(value).is_absolute():
        raise ValueError("Image member has unsafe path traversal")
    if parts[0] != "figures" or len(parts) < 3:
        raise ValueError("Expected a path under figures/<case>/")
    if PurePosixPath(value).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        raise ValueError("Metadata references a non-image member")
    return value


def referenced_images(metadata: Path) -> tuple[list[str], int]:
    images: set[str] = set()
    rows = 0
    with metadata.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            values = row.get("images")
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError("Metadata images must be a list of paths")
            images.update(relative_image_name(value) for value in values)
            rows += 1
    if not rows or not images:
        raise ValueError("Dataset metadata contains no referenced images")
    return sorted(images), rows


def _inside(base: Path, name: str) -> Path:
    target = base.joinpath(*PurePosixPath(name).parts)
    if target.is_symlink() or not target.resolve().is_relative_to(base.resolve()):
        raise ValueError("Asset path escapes its declared directory or uses a symlink")
    return target


def extract_referenced_figures(archive: Path, destination: Path, image_paths: list[str], *,
                               expected_sha256: str, expected_bytes: int,
                               existing_root: Path | None = None,
                               max_member_bytes: int = 50_000_000,
                               max_total_bytes: int = 3 * 1024**3) -> dict[str, Any]:
    """Verify pinned ZIP, extract selected members, compare existing pilot bytes."""
    if archive.is_symlink() or not archive.is_file() or archive.stat().st_size != expected_bytes:
        raise ValueError("Pinned figure archive is missing or has an unexpected size")
    if sha256_file(archive) != expected_sha256:
        raise ValueError("Pinned figure archive SHA256 mismatch")
    requested = sorted({relative_image_name(name) for name in image_paths})
    if not requested:
        raise ValueError("No figure members were requested")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    existing_verified = 0
    extracted = []
    with zipfile.ZipFile(archive) as bundle:
        infos = bundle.infolist()
        if len(infos) > 50_000 or sum(info.file_size for info in infos) > max_total_bytes:
            raise ValueError("Archive exceeds the allowed file count or expanded-size limit")
        counts = Counter(info.filename for info in infos)
        # Validate every member, even though only metadata-requested files are extracted.
        for info in infos:
            name = info.filename.rstrip("/")
            parts = name.split("/")
            if (not name or "\\" in name or ":" in name or "\0" in name
                    or PurePosixPath(name).is_absolute() or any(part in {"", ".", ".."} for part in parts)):
                raise ValueError("Unsafe archive member path")
            if stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1:
                raise ValueError("Symlink or encrypted archive member is not allowed")
            if info.file_size > max_member_bytes:
                raise ValueError("Archive member exceeds the allowed expanded size")
        for name in requested:
            if counts[name] != 1:
                raise ValueError(f"Expected exactly one requested archive image: {name}")
            info = bundle.getinfo(name)
            if info.is_dir():
                raise ValueError("Requested image is an archive directory")
            target = _inside(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            digest = hashlib.sha256()
            written = 0
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".partial", delete=False) as handle:
                    temporary = Path(handle.name)
                    with bundle.open(info) as source:
                        while block := source.read(1024 * 1024):
                            written += len(block)
                            if written > info.file_size or written > max_member_bytes:
                                raise ValueError("Expanded image exceeds its declared size")
                            digest.update(block)
                            handle.write(block)
                if written != info.file_size:
                    raise ValueError("Expanded image size differs from archive metadata")
                hexdigest = digest.hexdigest()
                if target.exists():
                    if not target.is_file() or sha256_file(target) != hexdigest:
                        raise ValueError("Previously prepared figure differs from the pinned archive")
                else:
                    temporary.replace(target)
                    temporary = None
                if existing_root is not None:
                    original = _inside(existing_root.resolve(), name)
                    if original.exists():
                        if not original.is_file() or sha256_file(original) != hexdigest:
                            raise ValueError("Existing pilot figure differs from the pinned archive")
                        existing_verified += 1
                status = target.stat()
                extracted.append({"path": str(target), "sha256": hexdigest,
                                  "bytes": written, "mtime_ns": status.st_mtime_ns})
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    return {"images": extracted, "existing_pilot_images_verified": existing_verified,
            "archive_sha256": expected_sha256, "referenced_images": len(requested)}


def _asset_entry(root: Path, path: Path, volume: str, remote: str, known: dict | None = None) -> dict:
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("Asset source must be a regular file inside the project")
    if not remote.startswith("/") or "\\" in remote or ":" in remote or any(p in {".", ".."} for p in remote.split("/")):
        raise ValueError("Remote asset path must be absolute and portable")
    before = path.stat()
    if known and before.st_size == known["bytes"] and before.st_mtime_ns == known["mtime_ns"]:
        digest = known["sha256"]
    else:
        digest = sha256_file(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Local asset changed while being hashed")
    return {"volume": volume, "local_path": path.resolve().relative_to(root).as_posix(),
            "remote_path": remote, "bytes": after.st_size, "sha256": digest,
            "mtime_ns": after.st_mtime_ns}


def prepare_assets(root: Path, scratch: Path) -> dict:
    """Create a portable inventory for the existing weights and full figure set."""
    root = root.resolve()
    scratch = scratch.resolve()
    project_temp = (root / "temp").resolve()
    if not scratch.is_relative_to(project_temp) or not scratch.is_relative_to(root):
        raise ValueError("Asset scratch must remain inside the project's temp directory")
    dataset = root / "data/benchmarks/chestagentbench"
    metadata = dataset / "metadata.jsonl"
    image_paths, metadata_rows = referenced_images(metadata)
    extracted = extract_referenced_figures(
        dataset / "archive/figures.zip", scratch / "dataset/raw", image_paths,
        expected_sha256=ARCHIVE_SHA256, expected_bytes=ARCHIVE_BYTES,
        existing_root=dataset / "raw",
    )
    files = []
    excluded_model_files = 0
    for model in HF_DIRECTORIES:
        directory = root / "weights/hf" / model
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Required local model directory is missing or a symlink")
        selected = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(directory)
            if len(relative.parts) != 1 or any(part.startswith(".") for part in relative.parts):
                excluded_model_files += 1
                continue
            if path.name not in HF_FILES and not _TENSOR.fullmatch(path.name):
                excluded_model_files += 1
                continue
            selected.append(path)
        if not any(_TENSOR.fullmatch(path.name) for path in selected) or not any(path.name == "config.json" for path in selected):
            raise ValueError("Model directory lacks configuration or tensor files")
        files.extend(_asset_entry(root, path, WEIGHTS_VOLUME, f"/hf/{model}/{path.name}") for path in selected)
    for relative in ("anomalyclip/epoch_15.pth", "anomalyclip/ViT-L-14-336px.pt",
                     "anomalyclip/manifest.json", f"torchxrayvision/{DETECTOR_FILENAME}", "download_manifest.json"):
        files.append(_asset_entry(root, root / "weights" / relative, WEIGHTS_VOLUME, "/" + relative))
    for image in extracted["images"]:
        path = Path(image["path"])
        relative = path.relative_to(scratch / "dataset/raw").as_posix()
        files.append(_asset_entry(root, path, DATA_VOLUME, "/benchmarks/chestagentbench/raw/" + relative, image))
    for name in ("metadata.jsonl", "README.md", "download_provenance.json"):
        files.append(_asset_entry(root, dataset / name, DATA_VOLUME, "/benchmarks/chestagentbench/" + name))
    preparation = dataset / "preparations/pilot-v2-seed20261027"
    mappings = {
        preparation / "development.questions.jsonl": "/cohorts/cab-dev/questions.jsonl",
        preparation / "image_audit.audited.jsonl": "/cohorts/cab-dev/audit.jsonl",
        preparation / "preparation.json": "/cohorts/cab-dev/preparation.json",
        preparation / "private_answer_keys/development.answers.jsonl": "/private/cab-dev/answers.jsonl",
        preparation / "reference_manifest.csv": "/references/cab-integration.csv",
        root / "infra/requests/chestagentbench-development.json": "/requests/cab-dev-full-v1.json",
        root / "infra/requests/chestagentbench-detectors.example.jsonl": "/detector-inputs/development.jsonl",
    }
    files.extend(_asset_entry(root, path, DATA_VOLUME, remote) for path, remote in mappings.items())
    identities = {(item["volume"], item["remote_path"]) for item in files}
    if len(identities) != len(files):
        raise ValueError("Duplicate remote asset destinations")
    by_volume = {volume: {"files": sum(item["volume"] == volume for item in files),
                          "bytes": sum(item["bytes"] for item in files if item["volume"] == volume)}
                 for volume in (WEIGHTS_VOLUME, DATA_VOLUME, OUTPUT_VOLUME)}
    return {"schema_version": 1, "files": sorted(files, key=lambda item: (item["volume"], item["remote_path"])),
            "total_bytes": sum(item["bytes"] for item in files), "total_files": len(files),
            "counts": {"by_volume": by_volume, "metadata_rows": metadata_rows,
                       "dataset_images": len(image_paths), "excluded_model_files": excluded_model_files,
                       "existing_pilot_images_verified": extracted["existing_pilot_images_verified"]},
            "dataset_archive_sha256": ARCHIVE_SHA256}
