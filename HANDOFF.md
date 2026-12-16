# Project handoff: PetFinder.my AI Fur-Raiser

Competition: [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good). Deadline: February 28, 2027, 11:59 PM UTC. Rules are summarised in `docs/RULES_VERIFIED.md`.

## State on December 16, 2026

The models are trained on the competition data and the app uses them. The app has rescuer, donor and sponsor views. Nothing is published yet.

| Model | Result | Baseline |
|---|---|---|
| Long-stay risk (LightGBM + Word/Char Text Blend) | ROC-AUC 0.698 (ECE 0.008) | 0.678 logistic regression |
| Photo popularity (MobileNetV3-Small, semi-sup distilled) | RMSE 18.94 (Spearman 0.377) | 20.59 constant guess |

## Commands

Setup and the notebook command are in `README.md`.

```powershell
python -m pytest tests/ -v --basetemp=".pytest_tmp"
node tests/test_app_logic.mjs
node tests/browser_check.mjs   # add --base-url <address> for a deployed site
python -m http.server 8080 --directory app
```

## Remaining

1. Create a public GitHub repository and push. Use a GitHub no-reply address for commits.
2. Publish `app/` with GitHub Pages, then run the browser check against the live address.
3. Publish the notebook on Kaggle with GPU and internet on, and confirm it runs end to end. It has not been run there.
4. Make screenshots, a cover image and a video of 3 minutes or less.
5. Add the live, repository, notebook and video links to `submission/writeup.md`, then submit on Kaggle.

## Notes

- `data/` holds the competition data. It is gitignored and must not be shared.
- `app/vendor/onnxruntime` holds three unmodified files from the npm release `onnxruntime-web` 1.31.1. The package has no license file, so `LICENSE` there carries the standard MIT text.
- `requirements.txt` has not been installed into a clean environment.
- Pledges, sponsor money and rate limits are simulated in the browser.
