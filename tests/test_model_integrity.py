"""Regression tests for SEC-16 model SHA-256 integrity verification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import pytest

from modules.model_integrity import (
    DEFAULT_MANIFEST_PATH,
    REPO_ROOT,
    compute_sha256,
    load_manifest,
    safe_joblib_load,
    verify_model_integrity,
)


class TestRepositoryModelsManifest:
    """Verify the committed repo models match models.sha256."""

    def test_manifest_exists_and_lists_all_pkl_models(self):
        manifest = load_manifest(DEFAULT_MANIFEST_PATH)
        expected_models = {
            p.relative_to(REPO_ROOT).as_posix()
            for p in (REPO_ROOT / "models").glob("*.pkl")
        }
        assert expected_models, "Expected at least one .pkl model in models/"
        assert expected_models.issubset(manifest.keys())

    @pytest.mark.parametrize(
        "rel_path",
        sorted(
            p.relative_to(REPO_ROOT).as_posix()
            for p in (REPO_ROOT / "models").glob("*.pkl")
        ),
    )
    def test_repo_model_checksum_matches_manifest(self, rel_path: str):
        digest = verify_model_integrity(rel_path)
        assert len(digest) == 64


class TestSafeJoblibLoad:
    """Ensure joblib.load is only invoked after passing SHA-256 verification."""

    def _create_model_and_manifest(self, tmp_path: Path, payload=None):
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        model_file = models_dir / "sample.pkl"
        joblib.dump(payload if payload is not None else {"ok": True}, model_file)
        digest = compute_sha256(model_file)
        manifest_file = tmp_path / "models.sha256"
        manifest_file.write_text(f"{digest}  models/sample.pkl\n", encoding="utf-8")
        return model_file, manifest_file, digest

    def test_valid_checksum_loads_model(self, tmp_path: Path):
        expected = {"label": "verified", "weights": [1, 2, 3]}
        model_file, manifest_file, _ = self._create_model_and_manifest(tmp_path, expected)

        loaded = safe_joblib_load(model_file, manifest_path=manifest_file, base_dir=tmp_path)
        assert loaded == expected

    def test_tampered_model_rejected_before_joblib_load(self, tmp_path: Path):
        model_file, manifest_file, _ = self._create_model_and_manifest(tmp_path)
        # Tamper with a byte after manifest generation
        model_file.write_bytes(model_file.read_bytes() + b"tampered")

        with patch("modules.model_integrity.joblib.load") as mock_load:
            with pytest.raises(ValueError, match="checksum mismatch"):
                safe_joblib_load(model_file, manifest_path=manifest_file, base_dir=tmp_path)
            mock_load.assert_not_called()

    def test_missing_manifest_entry_rejected_before_joblib_load(self, tmp_path: Path):
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        model_file = models_dir / "unlisted.pkl"
        joblib.dump({"unlisted": True}, model_file)
        manifest_file = tmp_path / "models.sha256"
        manifest_file.write_text("# empty manifest\n", encoding="utf-8")

        with patch("modules.model_integrity.joblib.load") as mock_load:
            with pytest.raises(ValueError, match="No SHA-256 entry"):
                safe_joblib_load(model_file, manifest_path=manifest_file, base_dir=tmp_path)
            mock_load.assert_not_called()

    def test_missing_manifest_file_rejected_before_joblib_load(self, tmp_path: Path):
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        model_file = models_dir / "sample.pkl"
        joblib.dump({"ok": True}, model_file)
        missing_manifest = tmp_path / "does_not_exist.sha256"

        with patch("modules.model_integrity.joblib.load") as mock_load:
            with pytest.raises(FileNotFoundError, match="manifest not found"):
                safe_joblib_load(model_file, manifest_path=missing_manifest, base_dir=tmp_path)
            mock_load.assert_not_called()

    def test_missing_model_file_rejected(self, tmp_path: Path):
        manifest_file = tmp_path / "models.sha256"
        manifest_file.write_text(f"{'0' * 64}  models/missing.pkl\n", encoding="utf-8")

        with patch("modules.model_integrity.joblib.load") as mock_load:
            with pytest.raises(FileNotFoundError, match="Model file not found"):
                safe_joblib_load(
                    tmp_path / "models" / "missing.pkl",
                    manifest_path=manifest_file,
                    base_dir=tmp_path,
                )
            mock_load.assert_not_called()

    def test_path_outside_base_dir_rejected(self, tmp_path: Path):
        base_dir = tmp_path / "repo"
        base_dir.mkdir()
        outside_model = tmp_path / "outside.pkl"
        joblib.dump({"evil": True}, outside_model)
        manifest_file = base_dir / "models.sha256"
        manifest_file.write_text(
            f"{compute_sha256(outside_model)}  outside.pkl\n", encoding="utf-8"
        )

        with patch("modules.model_integrity.joblib.load") as mock_load:
            with pytest.raises(ValueError, match="escapes allowed directory"):
                safe_joblib_load(outside_model, manifest_path=manifest_file, base_dir=base_dir)
            mock_load.assert_not_called()

    def test_malformed_manifest_digest_rejected(self, tmp_path: Path):
        manifest_file = tmp_path / "models.sha256"
        manifest_file.write_text("not-a-sha256  models/sample.pkl\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
            load_manifest(manifest_file)


def test_fake_news_engine_rejects_unverified_models(tmp_path: Path):
    """FakeNewsDetectionEngine must not load models when integrity verification fails."""
    from modules.fake_news_detection import FakeNewsDetectionEngine

    with patch("modules.fake_news_detection.safe_joblib_load", side_effect=ValueError("bad checksum")) as mock_safe:
        engine = FakeNewsDetectionEngine()
        assert mock_safe.called
        assert engine.model is None
        assert engine.vectorizer is None
