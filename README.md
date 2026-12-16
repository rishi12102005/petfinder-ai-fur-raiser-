# PetFinder.my — AI Fur-Raiser

Open-source digital fundraising system for the **[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)** Kaggle Research Hackathon. Code is licensed under the **MIT License** (`LICENSE`), and written documentation is licensed under **CC BY 4.0**.

## Structure
- `notebooks/petfinder_fundraising_model.ipynb` — End-to-end DS/ML notebook (EDA, grouped cross-validation, baselines, LightGBM risk model, MobileNetV3-Small photo model, error analysis, and export).
- `app/` — Static web application (`index.html`, `styles.css`, `src/inference.js`, `src/photo.js`, `src/fundraising.js`, `src/safeguards.js`, `src/demoPets.js`, `src/main.js`) performing 100% client-side browser inference.
- `tests/` — Python-to-JS LightGBM parity tests (`test_models.py`) JS logic/safeguard tests (`test_app_logic.mjs`) and a headless Chrome check (`browser_check.mjs`).
- `docs/` — Competition rules (`RULES_VERIFIED.md`) and care cost sources (`COST_SOURCES.md`).
- `submission/writeup.md` — Kaggle Writeup draft ($\le$ 1,500 words).

## Setup & Execution
1. Join the hackathon on Kaggle and download `petfinder-adoption-prediction` and `petfinder-pawpularity-score` into `data/` (or run the notebook directly on Kaggle).
2. Execute the notebook to train and export `adoption_risk_model.json`, `labels.json`, `photo_model.onnx` and `photo_model.json` in `app/models/`. The photo network needs `torch`, `torchvision`, `onnx` and a GPU for reasonable speed. Set up a virtual environment first (`requirements.txt` pins the CUDA 12.8 builds used here):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python -m nbconvert --to notebook --execute notebooks/petfinder_fundraising_model.ipynb --inplace --ExecutePreprocessor.timeout=1800
   ```
3. Run automated tests:
   ```powershell
   python -m pytest tests/test_models.py -v
   node tests/test_app_logic.mjs
   node tests/browser_check.mjs
   ```
   The browser check needs Chrome. It uses synthetic photos, and `--base-url <address>` checks a deployed site.
4. Serve `app/` with any static web server (e.g., `python -m http.server 8080 --directory app`) or deploy to GitHub Pages / Cloudflare Pages.
