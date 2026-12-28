"""
SHA-256 integrity verification helper for local ML model artifacts.

Prevents loading tampered or unlisted pickle/joblib files by verifying
a model file's SHA-256 digest against a pinned manifest (``models.sha256``)
before invoking ``joblib.load()``.
"""

from __future__ import annotations

import hmac
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "models.sha256"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_READ_CHUNK_SIZE = 65536


def compute_sha256(file_path: Union[str, Path]) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``file_path``."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while True:
            chunk = handle.read(_READ_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH) -> Dict[str, str]:
    """Parse a standard ``<sha256>  <relative_path>`` manifest file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model integrity manifest not found: {path}")

    entries: Dict[str, str] = {}
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed manifest entry at {path}:{line_no}")
        expected_hash, rel_path = parts[0], parts[1].strip()
        if rel_path.startswith("*"):
            rel_path = rel_path[1:]
        if not _SHA256_RE.match(expected_hash):
            raise ValueError(f"Invalid SHA-256 digest at {path}:{line_no}")
        normalized = rel_path.replace("\\", "/").lstrip("./")
        entries[normalized] = expected_hash.lower()

    return entries


def verify_model_integrity(
    model_path: Union[str, Path],
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    base_dir: Optional[Union[str, Path]] = None,
) -> str:
    """Verify ``model_path`` against its expected SHA-256 digest in ``manifest_path``.

    Returns the verified lowercase hex digest. Raises ``FileNotFoundError`` or
    ``ValueError`` if the manifest, model file, or checksum entry is missing,
    outside ``base_dir``, or does not match.
    """
    manifest = Path(manifest_path).resolve()
    root = Path(base_dir).resolve() if base_dir is not None else manifest.parent
    raw_model = Path(model_path)
    resolved_model = (root / raw_model).resolve() if not raw_model.is_absolute() else raw_model.resolve()

    try:
        rel_key = resolved_model.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Model path escapes allowed directory: {model_path}") from exc

    manifest_entries = load_manifest(manifest)
    expected = manifest_entries.get(rel_key)
    if expected is None:
        raise ValueError(f"No SHA-256 entry in manifest for model: {rel_key}")

    if not resolved_model.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved_model}")

    actual = compute_sha256(resolved_model)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"SHA-256 checksum mismatch for {rel_key}: "
            f"expected {expected}, got {actual}"
        )

    return actual


def safe_joblib_load(
    model_path: Union[str, Path],
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    base_dir: Optional[Union[str, Path]] = None,
) -> Any:
    """Verify a model's SHA-256 integrity BEFORE deserializing via ``joblib.load()``."""
    manifest = Path(manifest_path).resolve()
    root = Path(base_dir).resolve() if base_dir is not None else manifest.parent
    raw_model = Path(model_path)
    resolved_model = (root / raw_model).resolve() if not raw_model.is_absolute() else raw_model.resolve()

    verify_model_integrity(resolved_model, manifest_path=manifest, base_dir=root)
    return joblib.load(resolved_model)
