# Track 2 Malaysian Shelter Pilot Kit — Prospective Day-0 & Day-7 Engagement Protocol
> **Not used. Do not send during the competition:** the host asks entrants not to contact Malaysian shelters.

**English & Bahasa Malaysia Partner Brief | PDPA 2010/2024 Compliant | Zero App Changes Required**

---

## 1. Executive Summary (English)

### Why We Need Real Shelter Data (The Diagnosis)
Across 12,760 PetFinder.my development listings (4,755 rescuers), Day-0 listing profiles + photos + multilingual text reach a hard ceiling of **0.72–0.73 ROC-AUC** (~0.58 near the 30-day boundary between 8–30d and 31–90d). Fine-tuning vision backbones, distillation, and larger architectures gain `< +0.002` AUC on the same historical rows because **listing-time profiles cannot observe what happens after publication**: how many adopters view the listing, how many genuine inquiries arrive in Week 1, and how fast rescuers can reply.

### What the 30-Day Pilot Tests (60 Seconds per Listing)
We invite Malaysian shelters and independent rescue groups to join a **zero-cost, privacy-safe 30-day prospective cohort** (`N >= 250` fresh listings, target `500–1,000`):
1. **Day 0 (Publication):** Log standard listing details into `DAY0_LISTING_TEMPLATE.csv` (no personal names, phones, emails, or IC numbers). We freeze Day-0 model predictions cryptographically via `tools/prospective.py freeze` **before** any outcome is known.
2. **Days 1–7 (Week-1 Engagement):** Log anonymous aggregate counts (impressions, unique visitors, inquiries, rescuer replies) into `DAY7_ENGAGEMENT_TEMPLATE.csv`.
3. **Day 30+ (Outcome):** Record whether the pet was `adopted`, still `active`, `withdrawn`, or `unknown` in `DAY30_OUTCOMES_TEMPLATE.csv`.

### What Participating Shelters Receive
- **Free zero-server Care Plan & Sponsor Tool** (runs offline in any browser; RM 0 hosting cost).
- **Evidence-based Photo & Care Insights** showing which listing factors correlate with faster adoptions in their state.
- **Zero PDPA exposure:** Our importer (`tools/import_partner_csv.py`) automatically strips all Malaysian phone numbers, WhatsApp links, MyKad/IC numbers, emails, and URLs, and irreversibly hashes RescuerIDs and visitor keys with a partner-held salt.

---

## 2. Ringkasan Eksekutif (Bahasa Malaysia)

### Mengapa Kerjasama Pusat Perlindungan Diperlukan
Model sedia ada yang dilatih menggunakan 12,760 penyenaraian sejarah PetFinder.my mencapai had **0.72–0.73 ROC-AUC** kerana data hari pertama tidak menunjukkan jumlah tontonan, pertanyaan daripada pemohon, atau kelajuan balasan penyelamat pada minggu pertama.

### Langkah Ringkas Projek Rintis 30 Hari (60 Saat Setiap Haiwan)
1. **Hari 0 (Semasa Iklan Disiarkan):** Isi maklumat asas haiwan dalam `DAY0_LISTING_TEMPLATE.csv` (tanpa nombor telefon, e-mel atau kad pengenalan). Skor ramalan dibekukan sebelum keputusan diketahui.
2. **Hari 1–7 (Interaksi Minggu Pertama):** Rekod jumlah tontonan, pelawat unik, pertanyaan dan balasan dalam `DAY7_ENGAGEMENT_TEMPLATE.csv`.
3. **Hari 30+ (Keputusan):** Rekod status haiwan (`adopted`, `active`, `withdrawn`, atau `unknown`) dalam `DAY30_OUTCOMES_TEMPLATE.csv`.

### Perlindungan Data Peribadi (Akta PDPA 2010 / Pindaan 2024)
Skrip `tools/import_partner_csv.py` membuang secara automatik semua nombor telefon Malaysia, pautan WhatsApp, nombor MyKad, e-mel dan pautan web, serta menyulitkan ID penyelamat menggunakan hash sehala (SHA-256 bergaram). Tiada data peribadi penderma atau pemohon dikumpul.

---

## 3. Priority Malaysian Shelter & Platform Partners

| Priority | Partner | Location | Role in Pilot | Verified Public Contact |
|---|---|---|---|---|
| **Tier 1 (Platform)** | **PetFinder.my** (Andy Koh / Team) | Nationwide (Malaysia) | Native listing impressions, unique visitors, inquiry & reply timestamps | `https://www.petfinder.my/` / Kaggle competition host |
| **Tier 1 (Selangor/KL)** | **SPCA Selangor** | Ampang Jaya, Selangor | High-volume dog & cat intake/adoption records (ROS verified) | `https://www.spca.org.my/` · `enquiries@spca.org.my` |
| **Tier 1 (Selangor/KL)** | **PAWS Animal Welfare Society** | Ara Damansara, Selangor | Structured shelter intake & adoption log (~500+ pets/yr) | `https://www.paws.org.my/` · `pawshelter@gmail.com` |
| **Tier 1 (Selangor)** | **SCAS (Subang/Shah Alam)** / **MDDB** | Klang Valley | Dog-heavy rescue & senior-dog care cohorts | `https://www.malaysiandogsdeservebetter.com/` |
| **Tier 2 (Penang)** | **Cat Beach Sanctuary Penang** | Teluk Bahang, Penang | High-volume cat & kitten rescue cohort | `https://catbeachpenang.com/` |
| **Tier 2 (Penang)** | **SPCA Penang** | Jelutong, Penang | Northern Peninsula mixed dog & cat shelter | `https://spca-penang.net/` |
| **Tier 2 (Johor)** | **HOPE (Homeless & Orphan Pets Exist)** | Pekan Nanas, Johor | Large no-kill shelter (~3,000+ rescued dogs/cats) | `https://www.hopejb.org.my/` |
| **Tier 2 (N. Sembilan)** | **FurryKids Safehaven** | Seremban, N. Sembilan | Independent rescue shelter & medical-care cases | `https://furrykidssafehaven.org/` |
| **Tier 3 (East MY)** | **SPCA Kota Kinabalu** | Sabah | East Malaysia calibration cohort (under-represented in historical data) | `https://spcakk.org/` |
| **Tier 3 (East MY)** | **Sarawak SPCA (SSPCA)** | Kuching, Sarawak | East Malaysia shelter calibration cohort | `https://sspca.org.my/` |

---

## 4. Ready-to-Send Outreach Email Template (Bilingual)

**Subject:** Invitation: 30-Day Zero-Cost AI Adoption Support Pilot for Malaysian Shelters (PetFinder.my AI Fur Good)

> Hello [Shelter Name] Team,
>
> We are building **AI Fur-Raiser**, an open-source, zero-server browser tool for the *PetFinder.my — AI Fur Good* initiative that helps Malaysian rescuers estimate care budgets and prioritize sponsorship for pets likely to wait over 30 days.
>
> Our research on 12,760 historical listings proved that Day-0 profiles alone hit a ~0.72 AUC ceiling; the missing signal is Week-1 listing engagement (views, inquiries, and reply time). We would love to partner with **[Shelter Name]** on a simple, zero-cost **30-day prospective pilot** using three lightweight CSV sheets (no personal data collected — all phones, emails, and IDs are stripped and hashed automatically under Malaysia PDPA).
>
> *(BM)* Kami amat berbesar hati menjemput **[Nama Pusat]** menyertai projek rintis terbuka tanpa kos selama 30 hari ini untuk membantu haiwan yang paling memerlukan tajaan makanan dan rawatan veterinar.
>
> Could we share a 5-minute walkthrough this week?
>
> Warm regards,  
> AI Fur-Raiser Open-Source Team

---

## 5. Technical Pipeline Usage (End-to-End)

```bash
# 1. Convert shelter spreadsheets into PDPA-scrubbed JSONL files (incl. verified coverage for zero-event listings)
python tools/import_partner_csv.py \
  --day0 docs/partner_pilot/DAY0_LISTING_TEMPLATE.csv \
  --day7 docs/partner_pilot/DAY7_ENGAGEMENT_TEMPLATE.csv \
  --coverage docs/partner_pilot/DAY7_COVERAGE_TEMPLATE.csv \
  --day30 docs/partner_pilot/DAY30_OUTCOMES_TEMPLATE.csv \
  --out-dir data/review/pilot_cohort \
  --salt "$PARTNER_HASH_SALT"

# 2. Freeze Day-0 predictions BEFORE outcomes are known (within 24h of publication)
python tools/prospective.py freeze \
  data/review/pilot_cohort/listings.jsonl \
  data/review/pilot_cohort/snapshot.jsonl

# 3. After 30+ days, evaluate Day-0 model and extract verified active Day-7 features
python tools/prospective.py evaluate \
  --coverage data/review/pilot_cohort/coverage.jsonl \
  data/review/pilot_cohort/snapshot.jsonl \
  data/review/pilot_cohort/outcomes.jsonl \
  data/review/pilot_cohort/events.jsonl \
  data/review/pilot_cohort/day7_features.jsonl

# 4. Evaluate original vs recalibrated vs exposure vs full engagement with rescuer-disjoint temporal cutoff
python tools/day7_engagement.py 2027-02-01T00:00:00+08:00 \
  data/review/pilot_cohort/day7_features.jsonl
```
