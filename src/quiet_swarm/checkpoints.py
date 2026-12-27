"""Immutable SHA-256 checkpoint snapshots and single-command ledger verification."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_readonly_recursive(target: Path) -> None:
    """Make file or directory contents read-only across Windows and POSIX."""
    if target.is_file():
        mode = target.stat().st_mode
        os.chmod(target, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        return
    for p in target.rglob("*"):
        if p.is_file():
            mode = p.stat().st_mode
            os.chmod(p, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def create_stage_checkpoint(
    repo_root: Path,
    stage_name: str,
    artifact_paths: list[Path],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Snapshot stage manifests/reports into checkpoints/ckpt_<stage>/ and update ledger.json."""
    ckpt_root = repo_root / "checkpoints"
    ckpt_dir = ckpt_root / stage_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}
    for src in artifact_paths:
        src_abs = src if src.is_absolute() else (repo_root / src)
        if not src_abs.exists():
            raise FileNotFoundError(f"Checkpoint artifact missing: {src_abs}")
        rel = src_abs.relative_to(repo_root).as_posix()
        file_hashes[rel] = sha256_file(src_abs)
        dst = ckpt_dir / src_abs.name
        if dst.exists():
            os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
        shutil.copy2(src_abs, dst)
        file_hashes[dst.relative_to(repo_root).as_posix()] = sha256_file(dst)

    manifest = {
        "stage": stage_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "sha256": file_hashes,
    }
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    if manifest_path.exists():
        os.chmod(manifest_path, stat.S_IWRITE | stat.S_IREAD)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    set_readonly_recursive(ckpt_dir)

    ledger_path = ckpt_root / "ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        ledger = {"checkpoints": {}}

    ledger["checkpoints"][stage_name] = {
        "created_utc": manifest["created_utc"],
        "manifest_path": manifest_path.relative_to(repo_root).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "num_files": len(file_hashes),
    }
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8")

    # Render human-readable CHECKPOINT_LEDGER.md
    lines = [
        "# `quiet-swarm` Immutable Checkpoint Ledger",
        "",
        "| Stage | Created (UTC) | Manifest Path | Files | Manifest SHA-256 (16-char) |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for st_name, meta in sorted(ledger["checkpoints"].items()):
        lines.append(
            f"| `{st_name}` | `{meta['created_utc']}` | `{meta['manifest_path']}` | "
            f"{meta['num_files']} | `{meta['manifest_sha256'][:16]}` |"
        )
    (ckpt_root / "CHECKPOINT_LEDGER.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def verify_all_checkpoints(repo_root: Path) -> tuple[bool, list[str]]:
    """Verify every recorded checkpoint manifest and file SHA-256 digest."""
    ledger_path = repo_root / "checkpoints" / "ledger.json"
    if not ledger_path.exists():
        return False, ["checkpoints/ledger.json does not exist"]

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for stage_name, meta in ledger.get("checkpoints", {}).items():
        manifest_path = repo_root / meta["manifest_path"]
        if not manifest_path.exists():
            errors.append(f"[{stage_name}] Missing manifest: {manifest_path}")
            continue
        actual_m_sha = sha256_file(manifest_path)
        if actual_m_sha != meta["manifest_sha256"]:
            errors.append(f"[{stage_name}] Manifest SHA mismatch: {actual_m_sha} != {meta['manifest_sha256']}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel_path, expected_sha in manifest.get("sha256", {}).items():
            target = repo_root / rel_path
            if not target.exists():
                errors.append(f"[{stage_name}] Missing tracked file: {rel_path}")
                continue
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                errors.append(f"[{stage_name}] File tampered ({rel_path}): {actual_sha[:12]} != {expected_sha[:12]}")
    return (len(errors) == 0), errors
