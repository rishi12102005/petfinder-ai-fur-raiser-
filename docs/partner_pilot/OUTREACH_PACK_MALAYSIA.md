# Track B Malaysian Shelter Partner Outreach Pack (Ready to Send)

Use these pre-drafted bilingual (**English + Bahasa Malaysia**) outreach messages to launch the zero-cost, PDPA-compliant 30-day Track 2 pilot (`N >= 250–1,000` fresh listings). Attach or share the offline [shelter_logger.html](file:///d:/petfinder-ai-fur-good/docs/partner_pilot/shelter_logger.html) form (or the four CSV templates in `docs/partner_pilot/`).

---

## 1. Platform Partner — PetFinder.my (Highest Leverage: Native Views, Inquiries & CTR)
- **Target:** PetFinder.my Product / Data Team (`https://www.petfinder.my/`)
- **Why Tier 1:** Only platform with native listing impressions, feed rank position, unique visitors, inquiry timestamps, and rescuer reply latency across all Malaysian states (including Sabah & Sarawak).
- **Ready-to-send email:**

> **Subject:** Post-Competition Proposal: 30-Day PDPA-Safe Prospective Engagement & Photo-CTR Evaluation Pilot
>
> Dear PetFinder.my Team,
>
> Thank you for hosting *AI Fur Good*. On the 12,760 historical listings, Day-0 profiles + photos + multilingual text reach ~0.72–0.73 ROC-AUC (~0.58 near the 30-day boundary). Because historical rows contain no observed first-week listing activity, we cannot forecast Malaysian engagement gains until tested prospectively on real active Day-7 listings.
>
> To evaluate frozen Day-0 scores, recalibration alone, exposure, and full first-week engagement on the exact same active Day-7 listings—and to evaluate photo click-through separately using position-controlled impressions and clicks without substituting for Kaggle Pawpularity—we built a zero-PII **30-day telemetry pipeline** (`tools/prospective.py`, `tools/day7_engagement.py`, `tools/import_partner_csv.py`) that automatically strips phones, emails, WhatsApp links, and MyKad numbers and hashes RescuerIDs/visitor keys under Malaysia PDPA 2010/2024.
>
> Could we schedule a 15-minute call to review a small 30-day anonymized cohort export (300–1,000 fresh listings) or wire the Worker telemetry webhook?
>
> Best regards,  
> AI Fur-Raiser Team

---

## 2. Klang Valley Shelters — SPCA Selangor, PAWS & MDDB
- **Targets:**
  - **SPCA Selangor** (Ampang Jaya): `enquiries@spca.org.my` · `https://www.spca.org.my/`
  - **PAWS Animal Welfare Society** (Ara Damansara): `pawshelter@gmail.com` · `https://www.paws.org.my/`
  - **Malaysian Dogs Deserve Better (MDDB)**: `https://www.malaysiandogsdeservebetter.com/`
- **Ready-to-send bilingual email:**

> **Subject:** Free Zero-Server Adoption Budget Tool + 30-Day Pilot Invitation / Jemputan Projek Rintis 30 Hari Tanpa Kos
>
> Hello **[SPCA Selangor / PAWS / MDDB]** Team,
>
> We built **AI Fur-Raiser**, a free, open-source browser tool (RM 0 hosting, runs offline) designed for Malaysian animal rescues to estimate monthly care budgets and highlight pets likely to wait over 30 days for adoption.
>
> We would love to invite your team to a lightweight **30-day pilot** using our offline single-file logger (`shelter_logger.html` — takes ~45 seconds per pet on any phone or computer, no personal donor/adopter data collected). In exchange, you get:
> 1. Full free use of AI Fur-Raiser for your shelter listings & donor care-plan sharing;
> 2. A custom 30-day report showing which intake traits, photos, and Week-1 inquiry patterns predict long stays at your shelter.
>
> *(BM)* Kami amat berbesar hati menjemput pasukan **[Nama Pusat]** menyertai projek rintis terbuka tanpa kos selama 30 hari menggunakan borang luar talian (`shelter_logger.html`, ~45 saat setiap haiwan, mematuhi Akta PDPA tanpa sebarang nombor telefon, e-mel, atau MyKad).
>
> May we send you the 2-minute walkthrough link?
>
> Warm regards,  
> AI Fur-Raiser Team

---

## 3. Regional & East Malaysia Calibration Partners (Penang, Johor, Sabah, Sarawak)
- **Targets:**
  - **Cat Beach Sanctuary Penang**: `https://catbeachpenang.com/` (high-volume kitten/cat cohort)
  - **SPCA Penang**: `https://spca-penang.net/`
  - **HOPE (Homeless & Orphan Pets Exist, Johor)**: `https://www.hopejb.org.my/` (~3,000+ dogs/cats)
  - **FurryKids Safehaven (Negeri Sembilan)**: `https://furrykidssafehaven.org/`
  - **SPCA Kota Kinabalu (Sabah)**: `https://spcakk.org/`
  - **Sarawak SPCA (SSPCA, Kuching)**: `https://sspca.org.my/`
- **Why critical:** Historical PetFinder.my listings are heavily concentrated in Selangor/KL; East Malaysia and Northern/Southern cohorts directly close regional calibration bias (`ECE <= 0.03`).

---

## 4. What to Run the Day Partner CSVs Return (One Command)

```powershell
.venv\Scripts\python.exe tools/pilot_cli.py `
  --partner "SPCA_Selangor" `
  --day0 path\to\DAY0_LISTING.csv `
  --day7 path\to\DAY7_ENGAGEMENT.csv `
  --outcomes path\to\DAY30_OUTCOMES.csv `
  --photo-ctr path\to\PHOTO_CTR_LOG.csv `
  --cutoff 2027-02-01T00:00:00+08:00 `
  --out-dir data/review/pilot_spca_selangor
```

`tools/pilot_cli.py` automatically:
1. Validates CSV schemas & scrubs any accidental PDPA PII (phones, WhatsApp links, emails, MyKad IDs) via `tools/import_partner_csv.py`.
2. Runs `tools/track2_full_pipeline.py` (nonlinear species-aware right-censored survival + Day-7 engagement + position-debiased CTR SVR + quarterly recalibration).
3. Checks all 5 production promotion gates (`AUC gain >= +0.02`, Brier non-inferior, `ECE <= 0.03`, Stage-1 Acc `>= 80%`, healthy subgroup drift).
4. Generates a bilingual **Partner Feedback Report (`PARTNER_REPORT.md`)** ready to send back to the shelter.
