from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def package_release(config: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    release = config.get("release")
    if not isinstance(release, dict):
        raise ValueError("Config requires a 'release' mapping")

    config_path = Path(config["_config_path"])
    repo_root = config_path.parent.parent
    destination = Path(output_dir or release.get("output_dir", "dist/unnamed"))
    if not destination.is_absolute():
        destination = repo_root / destination
    destination.mkdir(parents=True, exist_ok=True)

    artifacts = release.get("artifacts", [])
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Release requires at least one artifact")

    packaged: list[dict[str, Any]] = []
    for entry in artifacts:
        if not isinstance(entry, dict) or "source" not in entry:
            raise ValueError(f"Invalid artifact entry: {entry!r}")
        source = Path(entry["source"])
        if not source.is_absolute():
            source = repo_root / source
        required = bool(entry.get("required", True))
        if not source.exists():
            if required:
                raise FileNotFoundError(source)
            continue
        target_name = str(entry.get("name", source.name))
        target = destination / target_name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        packaged.append(
            {
                "path": target_name,
                "bytes": target.stat().st_size,
                "sha256": sha256_file(target),
                "role": entry.get("role", "artifact"),
            }
        )

    manifest = {
        "schema_version": 1,
        "name": release.get("name", config["recipe"]),
        "recipe": config["recipe"],
        "license": release.get("license"),
        "datasets": release.get("datasets", []),
        "artifacts": packaged,
    }
    manifest_path = destination / "release.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def validate_release_manifest(path: str | Path) -> list[str]:
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for artifact in manifest.get("artifacts", []):
        artifact_path = manifest_path.parent / artifact["path"]
        if not artifact_path.exists():
            errors.append(f"missing: {artifact['path']}")
            continue
        if artifact_path.stat().st_size != artifact["bytes"]:
            errors.append(f"size mismatch: {artifact['path']}")
        if sha256_file(artifact_path) != artifact["sha256"]:
            errors.append(f"sha256 mismatch: {artifact['path']}")
    return errors
