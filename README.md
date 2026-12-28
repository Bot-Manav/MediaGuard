> **Archived / Superseded Prototype** — This repository is an earlier hackathon/course prototype kept strictly for history and is recommended for archiving.
> It has been superseded by **[MediaGuard3](https://github.com/Bot-Manav/MediaGuard3)**, which is the maintained successor codebase. Do not deploy or rely on this repository for real-world media verification or protection.

# MediaGuard

Early Streamlit prototype for combining text misinformation scoring, image analysis API calls, basic file/perceptual hashing, and an in-memory mock ledger into a single demo dashboard.

---

## Problem Statement

People encountering suspicious images, captions, or news headlines often want a quick way to check image authenticity, evaluate text credibility, and flag sensitive media against re-uploads. MediaGuard explored separating those concerns into independent Python modules (image check, fake news scoring, sensitive content check, hashing/verification, and risk aggregation) behind a single Streamlit UI.

---

## What It Actually Does

All features below are verified against the code in this repository; mock and placeholder components are labeled explicitly.

| Component | File | Real vs. Mock / Placeholder |
| --- | --- | --- |
| **Web UI (3 Personas, 3 Tabs)** | `streamlit_app.py` | **Real (untested on verification host).** Personas: *General User*, *Victim / Concerned User*, *Platform / Authority*. Tabs: *Upload & Analyze*, *Verify Content*, *Dashboard*. |
| **Upload Validation & Cleanup** | `modules/media_upload.py` | **Real.** Enforces a 10 MB limit, extension allowlist (`.jpg`, `.jpeg`, `.png`, `.webp`), `PIL.Image.verify()`, and deletes temporary files after processing or on validation failure. |
| **Fake News Text Scoring** | `modules/fake_news_detection.py` | **Real (local scikit-learn models).** Loads `models/fake_news_model.pkl` and `models/fake_news_vectorizer.pkl` after SHA-256 verification and returns probability-derived scores plus top TF-IDF × coefficient signal strings. |
| **Image Deepfake / Sensitive Check** | `modules/ai_analysis.py` | **Partial / custom API contract.** Posts raw PNG bytes to `AZURE_CONTENT_SAFETY_ENDPOINT` via `requests.post` and expects custom JSON keys (`deepfake_score`, `sensitive_score`, `manipulation_indicators`, `sensitive_indicators`). Returns `unknown` when unconfigured or on error. Does **not** load `models/deepfake_model.pkl`. |
| **Azure Text Content Safety** | `modules/content_safety_engine.py` | **Real SDK call (optional).** Wraps `azure-ai-contentsafety` `ContentSafetyClient.analyze_text()`. Fails silently to `None` in `streamlit_app.py` when credentials or the SDK are absent. *(Note: `services/content_safety_engine.py` is an unused duplicate wrapper.)* |
| **Cryptographic & Perceptual Hashing** | `modules/fingerprint_generator.py` | **Mixed (contains placeholder + MD5 fallback).** Computes a real SHA-256 file hash and SHA-256 metadata hash. Uses `imagehash.average_hash` when installed; falls back to non-cryptographic **MD5** over RGB mean/std if unavailable. **Placeholder:** `face_embedding_hash` is literally `md5(f"{width}x{height}")` — there is no face detection or face embedding model. |
| **Re-Upload Verification** | `modules/verification.py` | **In-memory session demo.** Compares hashes against `st.session_state.protected_fingerprints` (lost on refresh/restart). Exact SHA-256 check, perceptual hex distance/positional similarity, and positional character comparison on the placeholder face hash. |
| **Blockchain Traceability** | `modules/blockchain_layer.py` | **Mock / in-memory only.** Appends SHA-256-linked dicts to `self.mock_chain = []`. No real blockchain network is ever contacted — passing `use_testnet=False` only changes the `'blockchain_type'` string label to `'production'`. |
| **Trust & Risk Aggregator** | `modules/trust_aggregator.py` | **Real heuristic.** Weighted average (`0.4` image, `0.4` fake news, `0.2` sensitive content) returning a risk score, threat label, and static recommendation list. |
| **Model Integrity Verification** | `modules/model_integrity.py`, `models.sha256` | **Real (Phase 2 hardening).** Verifies path containment and constant-time (`hmac.compare_digest`) SHA-256 digest against `models.sha256` before calling `joblib.load()`. |
| **Result Display** | `modules/dashboard.py` & `streamlit_app.py` | **Real UI helpers.** Renders analysis metrics, hashes, mock ledger metadata, and session statistics. |

---

## Screenshots

No screenshots are included in this repository. The Streamlit UI could not be rendered or captured on the verification host because `streamlit` is not installed there.

---

## Tech Stack

Verified from `requirements.txt` and imports:

- **App Framework:** Streamlit (`streamlit>=1.28.0`)
- **ML & Data:** `scikit-learn>=1.3.0`, `joblib>=1.3.0`, `numpy>=1.24.0`, `pandas>=2.1.0`
- **Image Handling:** `pillow>=10.0.0`, `imagehash>=4.3.1` *(optional fallback if missing)*
- **HTTP & Cloud SDKs:** `requests>=2.32.0`, `azure-ai-contentsafety`, `azure-core`
- **Tests:** `pytest` (unit/regression tests in `tests/test_model_integrity.py`)
- **Listed in `requirements.txt` but not imported by active modules:** `opencv-python-headless>=4.8.0`, `beautifulsoup4>=4.12.0`, `pyyaml>=6.0`, `azure-ai-textanalytics`

---

## Setup & Local Usage

### 1. Clone and install dependencies

```bash
git clone https://github.com/Bot-Manav/MediaGuard.git
cd MediaGuard
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure optional environment variables

Copy `.env.example` to `.env` if you plan to test Azure integrations, and export the variables into your shell (this app does **not** load `.env` automatically via `python-dotenv`):

```bash
cp .env.example .env
```

Never commit `.env` or real API keys.

### 3. Verify model integrity and run checks

```bash
# Verify SHA-256 checksums for all 3 committed .pkl files
python -m pytest tests/test_model_integrity.py -v

# Syntax-check all Python files
python -m py_compile streamlit_app.py config/azure_config.py modules/*.py services/*.py tests/test_model_integrity.py
```

Manual checksum check (Linux/macOS):

```bash
sha256sum -c models.sha256
```

### 4. Run the Streamlit app locally

```bash
streamlit run streamlit_app.py
```

### Verification Status (2026-12-28)

On the verification host (`Python 3.15.2`, `pytest 9.2.0`):

- **Tested — Passed:** `pytest tests/test_model_integrity.py` → **12 passed in 0.83s** (confirms all 3 `.pkl` models in `models/` match `models.sha256` and tampered/unlisted/outside-dir models are rejected before `joblib.load()`).
- **Tested — Passed:** `python -m py_compile` across all **16** `.py` files → exit code `0`.
- **Untested on verification host:** `streamlit`, `imagehash`, `requests`, `azure-ai-contentsafety`, and `azure-ai-textanalytics` are **not installed** there, so `streamlit run streamlit_app.py`, image hashing via `imagehash`, and Azure API integrations were **not** executed end-to-end.

---

## Security Notes

### Hardening Changes Applied on `cleanup/recruiter-ready` (Uncommitted)

- **Model deserialization integrity (`SEC-16`):** Added `models.sha256` and `modules/model_integrity.py` (`safe_joblib_load()`), verifying allowed directory containment and constant-time SHA-256 checksums before `joblib.load()`. Wired into `modules/fake_news_detection.py`. Covered by 12 passing tests in `tests/test_model_integrity.py`.
- **Error disclosure & upload safety (`SEC-34`):** Removed `traceback.format_exc()` and raw exception details from Streamlit UI errors (`streamlit_app.py`, `modules/media_upload.py`); exceptions are logged server-side via Python's `logging` module. Added an explicit suffix allowlist (`.jpg`, `.jpeg`, `.png`, `.webp`), strict rejection when `image.verify()` fails, and temp-file cleanup on failure in `modules/media_upload.py`.
- **Repository hygiene:** Staged removal of 9 previously tracked `.pyc` files under `modules/__pycache__/`, added `.gitignore` (ignores caches, virtualenvs, `.env*` except `.env.example`, logs, local DBs, and new `.pkl`/`.joblib` binaries), and added `.env.example` with placeholder values only.

### Environment Variables

See `.env.example` for the template. No secret values are stored in the repository.

| Variable | Used By | Purpose |
| --- | --- | --- |
| `AZURE_CONTENT_SAFETY_ENDPOINT` | `modules/ai_analysis.py`, `modules/content_safety_engine.py` | Endpoint URL for Azure Content Safety (note schema mismatch under Known Limitations). |
| `AZURE_CONTENT_SAFETY_KEY` | `modules/ai_analysis.py`, `modules/content_safety_engine.py` | API key for Azure Content Safety. |
| `AZURE_LANGUAGE_ENDPOINT` | `config/azure_config.py`, `modules/ai_analysis.py` | Read from env, currently not called by active analysis requests. |
| `AZURE_LANGUAGE_KEY` | `config/azure_config.py`, `modules/ai_analysis.py` | Read from env, currently not called by active analysis requests. |
| `AZURE_OPENAI_ENDPOINT` | `config/azure_config.py` | Unused placeholder config from earlier iteration. |
| `AZURE_OPENAI_KEY` | `config/azure_config.py` | Unused placeholder config from earlier iteration. |

### Demo / Non-Cryptographic Disclosures

- **Non-cryptographic MD5 (`SEC-47`):** `modules/fingerprint_generator.py` uses `hashlib.md5` only for a fallback image-statistics hash and the placeholder dimension-based `face_embedding_hash` (not for passwords, authentication, or signatures).
- **Mock blockchain (`SEC-47`):** `modules/blockchain_layer.py` is an in-memory demonstration list and provides no real immutability, consensus, or persistence.
- **No live deployment:** No active cloud deployment exists. An earlier Azure App Service workflow was removed in commit `b4f485b`.

---

## Known Limitations

- **Superseded prototype:** Use [MediaGuard3](https://github.com/Bot-Manav/MediaGuard3) for the later iteration of this project.
- **No real blockchain:** `BlockchainTraceability` stores blocks only in memory (`self.mock_chain = []`). Setting `use_testnet=False` only changes the output label string to `'production'`.
- **Placeholder face hash produces false matches:** `_generate_face_embedding_hash()` hashes `f"{width}x{height}"` with MD5. Any two unrelated images with the same dimensions will score **100%** in `VerificationEngine._check_face_similarity()`.
- **No persistent storage:** Protected fingerprints live only in `st.session_state.protected_fingerprints` and disappear on page refresh or server restart.
- **Unused local deepfake model & API schema mismatch:** `models/deepfake_model.pkl` is tracked and checksum-verified, but `modules/ai_analysis.py` does not load it. Instead, `modules/ai_analysis.py` sends raw image bytes directly to `AZURE_CONTENT_SAFETY_ENDPOINT` expecting custom keys (`deepfake_score`, `sensitive_score`) that do not match the standard Azure Content Safety REST API.
- **Aggregator field mismatch:** `modules/content_safety_engine.py` returns `risk_score`, whereas `modules/trust_aggregator.py` reads `sensitive_score`, so sensitive text risk defaults to `0.0` when passed directly from `modules/content_safety_engine.py`. Line 42 of `modules/content_safety_engine.py` also reads `c.confidence`, which may fail depending on the installed `azure-ai-contentsafety` SDK model version.
- **Operator-precedence quirk (`modules/fake_news_detection.py`):** Line 64 in the working tree (line 53 in `HEAD`) writes `if not self.model or not self.vectorizer or not self.feature_names is not None:`. Because `is not` binds tighter than `not`, Python parses this as `not (self.feature_names is not None)` (equivalent to `self.feature_names is None`). It avoids a NumPy truth-value error by accident, though it reads confusingly and should be written as `self.feature_names is None` if maintained.
- **Verification tab error handling:** In `streamlit_app.py`, `render_verification_tab()` does not check whether `media_data is None` before passing it to `FingerprintGenerator.generate()`, falling through to the generic error handler on invalid uploads.
- **Leftover / unused files:** `services/content_safety_engine.py` (unused duplicate), `config/azure_config.py` (unused), and `mediaguard_datasets/hi.txt` (placeholder greeting file). `train_models.py` was deleted in commit `44f0e18`, so no reproducible model training script or dataset is included.

---

## My Role & Team

Solo repository by **Dedakiya Manavkumar Divyeshbhai** (`Bot-Manav`).

## License

Provided under the [MIT License](LICENSE).
