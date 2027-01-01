# Rules Verification & Compliance Matrix

Checked December 19, 2026 against the verbatim competition rules (`Kaggle/competition_rules_full.txt`, retrieved locally via authenticated Kaggle API), the official organizer briefing ([https://www.petfinder.my/AIFurGood](https://www.petfinder.my/AIFurGood)).

## 1. Key Dates (All Times 11:59 PM UTC)

| Milestone | Date | Source |
|---|---|---|
| Competition Start | December 15, 2026 | Kaggle Overview |
| **Operational Entry & Team Merger Cutoff** | **February 21, 2027** (`2027-02-22 05:29 IST`) | Organizer briefing ([petfinder.my/AIFurGood](https://www.petfinder.my/AIFurGood)) — treated as hard cutoff even though Kaggle API `mergerDeadline` reports Feb 28 |
| **Final Submission Deadline** | **February 28, 2027** (`2027-03-01 05:29 IST`) | Kaggle Overview & Rules |
| Anticipated Winners Announcement | April 30, 2027 (subject to judging volume) | Kaggle Overview |

## 2. Rule-by-Rule Compliance Mapping

| Rule / Requirement | Requirement Summary | Repository Evidence / Status |
|---|---|---|
| **No Live Scraping** (Data Tab & Organizer Briefing) | Zero scraping, crawling, or automated requests to live PetFinder.my endpoints | **Compliant:** `app/index.html` enforces `default-src 'self'; connect-src 'self'`; `tests/browser_check.mjs` verifies zero third-party network requests. |
| **Purely Digital Fundraising** (Overview) | No physical merchandise, warehousing, or shipping logistics | **Compliant:** Care milestones, sponsor pool allocation, and digital photo quality checks only. |
| **Starter Data Scope & Non-Redistribution** (`Rule B.4.a/b`) | Keep raw competition data local/private; do not redistribute raw rows or photos to non-participants | **Compliant:** `data/` is gitignored; `tools/audit_data.py` checks local files without printing rows. Public app uses learned weights (`app/models/*`), invented `DEMO_PETS`, and generated fictional illustrations (`app/assets/*.webp`). |
| **Team & Submission Limits** (`Rule B.1–B.2`) | Max 5 members; max 1 final Kaggle Writeup (<= 1,500 words) | **Compliant:** Solo/team ready; `tools/verify_run.py` asserts `len(writeup.split()) <= 1500`. |
| **Open-Source Winner License** (`Rule B.5 / A.4`) | OSI-approved license for ML + app source code (`MIT` / `Apache 2.0`), `CC BY 4.0` for written docs, no commercial/nonprofit restriction | **Compliant:** [LICENSE](../LICENSE) (`MIT` for code) + [LICENSE-DOCS](../LICENSE-DOCS) (`CC BY 4.0` for documentation/writeup) + `app/vendor/onnxruntime/LICENSE` (`MIT`). |
| **External Pretrained Models & Tools** (`Rule B.6`) | Publicly available at reasonable cost with commercial-use rights | **Met as far as the published licences show:** PE-Core weights and ONNX Runtime are Apache-2.0 and MIT. See the section below for what stays unknown. |
| **AI Development Tooling Disclosure** (Host Addison Howard, [`Discussion #768803`](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/768803)) | AI coding tools allowed; document how AI tools were used | **Compliant:** Disclosed below and in `README.md` / `submission/writeup.md`. |
| **2-Option Cost + Break-Even Estimate** (Host Mongrel Jedi, [`Discussion #768559`](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/768559)) | Present monthly hosting/inference cost per 1,000 users and compare API vs. self-hosted with break-even | **Compliant:** Implemented interactively in `Costs & funds` (`compareDeploymentOptions`) and tabulated in `submission/writeup.md`. |
| **Demo Video & Photo Safety** ([`#768581`](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/768581), [`#770040`](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/770040)) | YouTube walkthrough <= 3:00; avoid redistributing raw starter photos publicly | **Local artifact prepared:** `submission/media/walkthrough.mp4` uses generated fictional pet artwork and is 172.6 s. Public upload/playback and final submission remain pending. |
| **No Embedded Credentials** (Overview) | Zero API keys, tokens, or passwords in repo/notebook/writeup | **Compliant:** Client-only static demo requires no secrets; optional deploy uses GitHub Secrets. |

## 3. AI Tooling Disclosure (`Discussion #768803`)

AI coding and research assistants (including Claude Code and Google Antigravity) were used to help draft code refactors, documentation audits, test scripts, and design reviews. All model metrics, parity checks, payload byte measurements, and browser assertions are executed deterministically by Python (`pytest`, `tools/verify_run.py`), Node (`tests/test_app_logic.mjs`), and headless Chrome (`tests/browser_check.mjs`) — participants remain solely responsible for verifying every claim, artifact, and submission before deadline.

## Pretrained weights and the commercial-licence rule (Kaggle FAQ 772118), updated December 31, 2026

The shipped app uses one set of pretrained weights: `timm/PE-Core-B-16` (Meta, Apache-2.0), frozen. The notebook reads no outside dataset.

On December 31 the earlier photo network was removed: a MobileNetV3-Large that started from torchvision ImageNet-1K weights and learned from DINOv2 and SigLIP2 teachers. ImageNet images are offered for research use, and the rule does not say whether it covers training data as well as the licence on the weights. The host has not been asked and has not answered that question.

What stays unknown: PE-Core's authors state no ImageNet use in its training, but its data curation is not fully described.

## Host rulings from the discussion forum (read December 31, 2026)

| Ruling | What the entry does |
|---|---|
| Starter photos may appear in the demo and video with PetFinder.my credit; do not offer the raw data for download | The app uses its own generated pets; the footer credits the data |
| Trained weights may be public and run in the browser | Weights ship in `app/models/` |
| External data and pretrained models must allow commercial use | See the section above |
| Winners provide weights and documentation so PetFinder.my can retrain without a private framework | `README.md`, "Retraining with new data" |
| AI coding tools are allowed | Disclosed |
| If the PetFinder.my name or logo is shown, say it is a contest entry and not an official service | App footer, writeup and README say so |
| Not Malaysia only: the first audience is Malaysian, later global; tools should be adaptable to other places (771233, 772279, welcome thread) | Writeup, "Beyond Malaysia". The app itself is still RM and Malaysian states only |
| Simulated payments are fine; no provider integration is needed | All payments are simulated and labelled |
| Do not contact Malaysian shelters | No contact made |
| Compare API and self-hosted cost, ideally with break-even; staff time need not be costed | Writeup and the Running costs view |
