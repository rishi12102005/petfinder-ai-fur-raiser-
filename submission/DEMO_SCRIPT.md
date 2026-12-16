# Demo Video Script (Target: 2m 45s — strictly <= 3:00)

**Goal:** Pass the Top-100 video screening by clearly showing the working live system on fresh inputs, real browser ML inference, simulated funding mechanics, and `$0` server inference cost.

## 0:00 – 0:30 | Problem & Zero-Cost Architecture
- Show the live GitHub Pages URL and top status badge (`Trained Browser Models Loaded` · `Server Inference: RM 0 per 1,000 users`).
- Explain in 2 sentences: passive "Donate Now" buttons don't tell donors which pet needs help or what funds buy, and shelters cannot afford expensive AI servers. Everything here runs in the visitor's browser.

## 0:30 – 1:25 | Rescuer View (Fresh Inputs & Live Photo Check)
- Click **Load Sample: Senior Injured Dog** (or enter a fresh pet profile) and click **Run Client-Side ML & Generate Campaign**.
- Point out **Long-Stay Risk (>30d)** (LightGBM + Text Blend, ROC-AUC `0.697`, ECE `0.006`), **Key Care & Risk Drivers**, and **Care Goal (RM)**.
- Edit one clinic cost (e.g., Vaccination RM) to show live milestone recalculation.
- Upload a pet photo -> show **Predicted Photo Popularity** (MobileNetV3-Small ONNX) and the precision-gated **Photo Appeal Tips**.

## 1:25 – 2:05 | Donor View (Simulated Pledge & Abuse Guards)
- Switch to **Donor: campaign and pledge**.
- Submit a simulated pledge with **Sponsor Match (+50%)** checked -> show the 97% recipient / 3% gateway / 0% platform ledger entry and progress bar update.
- Briefly trigger an invalid input or rapid-click rate limit to show the built-in safeguards.

## 2:05 – 2:30 | Sponsor View (Shared Pool Ranking)
- Switch to **Sponsor: shared pool** -> enter a pool amount and show pets ranked highest long-stay risk first (matching the `81.7%` vs `49.7%` out-of-fold targeting replay).

## 2:30 – 2:45 | Cost Proof & Wrap-Up
- Open Browser DevTools **Network** tab: show zero external API calls and zero `PetFinder.my` requests.
- Summarize: MIT-licensed code, public Kaggle Notebook, and `RM 0` server inference cost.
