> **Superseded by `backend/`. Do not deploy this.** Its payment callback would reject real Billplz payments, and one release can be counted twice.

# AI Fur-Raiser — Production Escrow & NGO Verification Reference Backend

> **Status:** Deployable reference architecture outside `app/`. The competition demo in `app/` remains 100% static with zero server inference cost (`RM 0/mo`) and no real payment handling.

## Why This Exists

The browser app handles 100% of ML inference (profile wait-risk, Pawpularity photo check, and closer PE-Core check) on the user's device at `RM 0` server cost. However, moving from a competition simulation to real Malaysian donations requires a tiny, auditable server layer for three things a static page cannot do safely:

1. **Payment Gateway Verification (Billplz DuitNow QR / FPX):** Cryptographic `X-Signature` HMAC-SHA256 verification and idempotent `bill_id` deduplication.
2. **Milestone Escrow Ledger:** Holding donor funds (`held`) until a vet/supplier receipt is uploaded (`receipt_uploaded`), reviewed (`reviewer_approved`), and released (`released`) — or rejected and refunded (`reviewer_rejected -> refunded`).
3. **Malaysian NGO / ROS Verification:** Ensuring payouts only target verified Malaysian rescue societies (ROS `PPM-...` / SSM CLBG registration) rather than unverified personal bank accounts.

## Architecture & Monthly Cost (Malaysia)

| Component | Purpose | Free Tier / Paid Cost |
|---|---|---|
| **Cloudflare Pages** (`app/`) | Static frontend + browser ONNX inference | **RM 0 / mo** (unlimited static requests within fair use) |
| **Cloudflare Workers** (`cloudflare-worker.js`) | Billplz webhook + escrow state transitions | **RM 0 / mo** up to 100k req/day (~**RM 22.50 / mo** Paid tier above that) |
| **Cloudflare D1** (`schema.sql`) | ACID SQLite escrow ledger & NGO registry | **RM 0 / mo** (5M reads/day, 100k writes/day free) |
| **Billplz Basic** (DuitNow QR / FPX) | Malaysian payment settlement | **RM 50 one-time** QR activation; **1.5%** QR or **RM 1.25** FPX per gift |

## Security & Malaysia PDPA (2010 / 2024 Amendment) Guarantees

- **Constant-time HMAC-SHA256 (`X-Signature`):** Rejects forged or tampered Billplz webhooks before touching the database.
- **Replay & Double-Release Protection:** `billplz_bill_id` is `UNIQUE` in D1; escrow state transitions follow a strict directed acyclic graph (`held -> receipt_uploaded -> reviewer_approved -> released` or `-> reviewer_rejected -> refunded`).
- **Flagged Campaign Gate:** Campaigns with `requires_human_review = 1` (e.g., serious medical claim, goal > RM 2,500, or suspicious self-reported photo count swing) cannot transition to `released` unless both `receipt_uploaded` AND `reviewer_approved` are true.
- **PDPA PII Scrubbing:** Donor display names and public responses are scrubbed of Malaysian phone numbers, MyKad/IC numbers (`YYMMDD-PB-####`), emails, URLs, and social handles. Raw NGO payout account numbers are never stored in D1 (only a SHA-256 verification digest).

## Deployment Steps

```bash
cd reference-backend
wrangler d1 create ai-fur-raiser-escrow
# Paste the returned database_id into wrangler.toml
wrangler d1 execute ai-fur-raiser-escrow --file=./schema.sql
wrangler secret put BILLPLZ_X_SIGNATURE_KEY
wrangler secret put REVIEWER_API_TOKEN
wrangler deploy
```

## Track 2 Telemetry & Continuous Governance Endpoints

In addition to Billplz escrow & ROS/SSM verification, `cloudflare-worker.js` and `schema.sql` include authenticated endpoints for all four post-launch modeling priorities:

- `POST /api/telemetry/day0` — Freezes Day-0 structured intake (`intake_type`, `weight_kg`, `temperament_tag`, `vet_severity_tier`), routes into Two-Stage Triage (`stage1_high_conf` vs `stage2_day7_recheck`), and sets `day21_kitten_flag` for single kittens (`< 4m`, `p >= 0.35`).
- `POST /api/telemetry/day7` — Ingests verified Day-7 engagement snapshots (`impressions_7d`, `views_7d`, `unique_visitors_7d`, `inquiries_7d`, `replies_7d`, `median_reply_hours`).
- `POST /api/telemetry/photo-ctr` — Logs feed-position photo impressions & clicks (`feed_position`, `impressions`, `clicks`, `lap_sharpness`) for position-debiased Empirical-Bayes CTR retraining (`tools/photo_ctr_and_quality_pipeline.py`).
- `POST /api/admin/recalibration-audit` — Records quarterly rolling ECE & subgroup drift reports (`tools/recalibrate_and_monitor.py`).

Run the end-to-end Track 2 training & governance pipeline on partner CSV batches:

```bash
python tools/track2_full_pipeline.py --day0 DAY0.csv --day7 DAY7.csv --outcomes DAY30.csv --cutoff 2027-02-01T00:00:00+08:00
```

## Verification

Run the automated unit & webhook integration tests locally (zero external network calls):

```bash
node --test tests/test_backend_escrow.mjs
```
