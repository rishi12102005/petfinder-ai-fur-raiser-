# Progress as of December 16, 2026

Entry for [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good). Deadline: February 28, 2027, 11:59 PM UTC.

**In short:** the models, the app, the tests and the writeup draft are done, and the code is on GitHub. The live site, the Kaggle notebook, the images, the video and the submission are not done.

## Done

| Area | What was done |
|---|---|
| Rules | Read from the official Kaggle pages and summarised in `docs/RULES_VERIFIED.md` |
| Data | Competition data downloaded. It stays on the local PC and is not in the repository |
| Fixes | Browser and notebook now compute the same inputs. Form inputs, pledge limits and stale results fixed |
| Models | Both trained on the competition data and exported for the browser |
| App | Rescuer, donor and sponsor views, a shared sponsor pool, editable care costs, keyboard and contrast checks |
| Runtime | Stable `onnxruntime-web` 1.31.1 |
| Tests | 11 Python tests, the JavaScript tests and the headless Chrome check passed on the last run |
| Documents | Writeup tightened for link headroom, care cost sources recorded, `DEMO_SCRIPT.md` and Pages workflow added |
| Repository | Public: <https://github.com/rishi12102005/petfinder-ai-fur-raiser-> (SHA-256 object format) |

## Measured results

| Measure | Result | Compared with |
|---|---|---|
| Long-stay risk, ROC-AUC | 0.698 (ECE 0.008) | 0.678 for logistic regression |
| Photo popularity, RMSE (lower is better) | 18.94 (Spearman 0.377) | 20.59 for guessing the average |
| Funded pets that really stayed long (pool covers 10%) | 81.6% | 49.7% at random |
| Browser against Python, 30 real photos | 0.03 points out of 100 at most | |

The photo score is a weak signal. All payments and sponsor money are simulated.

## Remaining

1. Publish `app/` with GitHub Pages and run `node tests/browser_check.mjs --base-url <address>` against it.
2. Publish the notebook on Kaggle with GPU and internet on, and confirm it runs end to end.
3. Take screenshots and make a cover image.
4. Record a video of 3 minutes or less and upload it to YouTube.
5. Add the live site, repository, notebook and video links to `submission/writeup.md`.
6. Submit the writeup on Kaggle.

## Open points

- `requirements.txt` has not been installed into a clean environment.
- Food, minor injury and serious condition costs are assumptions. The other costs come from low-cost or single-clinic prices.
- The revenue scenarios in the writeup are chosen figures with no data behind them.
- The writeup is at about 1,420 of 1,500 words, so there is little room for links.
- The page has not been tested with real rescuers or donors.
- Older tools may not be able to clone a SHA-256 repository.
