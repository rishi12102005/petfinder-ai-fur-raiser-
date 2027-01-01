# Cost, Fee, Hosting & Economic Sources

Updated December 19, 2026. Every numeric default used in [app/src/fundraising.js](../app/src/fundraising.js), the `Costs & funds` tab, and [submission/writeup.md](../submission/writeup.md) is listed below, separating **published vendor rates** from **editable planning assumptions**.

> [!IMPORTANT]
> Actual funds raised by this research demo are **RM 0**. All pledges, sponsor matches, and gateway receipts in the app are simulated.

## 1. Payment Processing & Payout Fees (`PAYMENT_METHODS` & `PAYOUT_FEE_SEN`)

Source: [Billplz Basic Pricing](https://main.billplz.com/pricing) and [Billplz Terms](https://main.billplz.com/terms) (read December 17, 2026; rates exclude applicable tax).

| Method / Fee | App Constant | Rate | Notes |
|---|---|---|---|
| DuitNow QR or e-wallet (default) | `wallet` | `1.5%` (`15` permille) | Default because low flat impact on small pledges (`RM 0.30` on `RM 20`) |
| FPX online banking (B2C) | `fpx` | `RM 1.25` flat (`125` sen) | Takes `12.5%` of `RM 10`, `1.25%` of `RM 100` |
| Malaysian card | `card` | `1.8%` (`18` permille) | Illustrative card rate |
| DuitNow QR activation | `QR_ACTIVATION_ONCE_MYR` | `RM 50` activation fee (the terms also use this name for renewal and maintenance; confirm with Billplz) | Excluded from per-pledge receipts; included in break-even analysis |
| Sponsor payout bank transfer | `PAYOUT_FEE_SEN` | `RM 1.25` flat per pet transfer | Applied in `allocateSponsorPool` replay and Sponsor Studio |
| Platform fee | `PLATFORM_FEE_RATE` | `0%` | PetFinder.my takes nothing in the proposed model |

## 2. Editable Care-Cost Planning Defaults (`CARE_COSTS_MYR`)

These are **starting planning values editable by rescuers**, not veterinary quotes.

Every default below is **our own assumption**. The last column records only what the named page states (read December 2026).

| Item | Key | Default (MYR) | What the page states |
|---|---|---|---|
| Cat food / month | `foodCatMonth` | `RM 60` | [RinggitPlus Cat Cost Guide](https://ringgitplus.com/en/blog/financial-planning/are-you-kitten-me-the-real-cost-of-a-cat-in-malaysia.html) gives a range only, about RM 40 to over RM 200 |
| Dog food / month | `foodDogMonth` | `RM 150` | [RinggitPlus Dog Cost Guide](https://ringgitplus.com/en/blog/personal-finance-news/from-puppy-love-to-financial-planning-the-cost-of-dog-ownership-in-malaysia.html) gives a range only, about RM 50 to over RM 300 |
| Vaccination / pet | `vaccinationPerPet` | `RM 60` | [SPCA Selangor](https://www.spca.org.my/what-we-do/spay-neuter/): RM 50. [Super Pawers (SPAC)](https://qmed.asia/spac/): RM 50 cat, RM 60 dog |
| Deworming / pet | `dewormingPerPet` | `RM 5` | [SPCA Selangor](https://www.spca.org.my/what-we-do/spay-neuter/): RM 5 |
| Spay / neuter / pet | `sterilizationPerPet` | `RM 150` | [SPCA Selangor](https://www.spca.org.my/what-we-do/spay-neuter/): RM 120 cat, RM 180 dog |
| Minor injury recovery | `minorInjury` | `RM 100` | No cited price |
| Serious medical condition | `seriousInjury` | `RM 600` | No cited price |

## 3. Hosting, Inference & 2-Option Deployment Benchmark

Checked December 19, 2026.

| Deployment Option | Fixed Monthly Hosting / Server | Variable Photo Inference | Key Provider Limits / Citation |
|---|---|---|---|
| **Option A — Static Browser ONNX (proposed judge-demo architecture)** | **RM 0/mo** static assets (`RM 22.50/mo` ~USD 5 optional only if exceeding free Workers webhook quota) | **RM 0** (runs client-side in WebAssembly) | This is a cost estimate, not a live deployment. [Cloudflare Pages Limits](https://developers.cloudflare.com/pages/platform/limits/): `500` builds/mo, `20,000` files, `25 MiB` max file size, free static asset bandwidth; [Cloudflare Developer Platform Pricing](https://www.cloudflare.com/plans/developer-platform-pricing/): Workers Free `100,000` req/day, `10 ms` CPU/req; Paid starts at `USD 5/mo`. See also [Pages Functions Pricing](https://developers.cloudflare.com/pages/functions/pricing/). |
| **Option B — Hosted Cloud Inference API (Comparison Baseline)** | **RM 180/mo** illustrative planning baseline (always-on managed container + model endpoint) | **RM 0.10/photo** (`10` sen/call) | Planning comparison benchmark (not a vendor quote) representing a typical small server-side vision API stack to illustrate break-even sensitivity per Host Mongrel Jedi (`Discussion #768559`). |

**Hosting status:** no live site is currently deployed. A Cloudflare Pages static judge demo is a proposed competition presentation option; it would not process real donations. [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) state it is not intended for e-commerce or sites primarily facilitating commercial transactions (`100 GB`/month soft limit).

## 4. Behavioral & Nonprofit Conversion Literature

- **Matching-grant precedent:** Karlan & List (via [J-PAL summary PDF](https://www.povertyactionlab.org/print/pdf/node/1448?lang=en)) studied matching offers in US charitable direct mail and reported that a match raised giving. Our app's `50%` simulated sponsor match (`SPONSOR_MATCH_RATE = 0.5`) is untested in Malaysia.
- **Website giving benchmark:** [M+R Benchmarks 2026](https://mrbenchmarks.com/website-performance/) reports `1.6%` of nonprofit website visitors gave. This is **not** Malaysian animal-rescue data; low (`0.5%`), middle (`2.0%`), and high (`5.0%`) conversion values in the app and writeup are illustrative sensitivity scenarios only.

## 5. Excluded Costs (Disclosed Transparently)

Domain registration, tax on payment fees, human verification and moderation time, refund/dispute handling, legal/privacy compliance, and production backend reconciliation are excluded from the illustrative net-after-fee calculation. Replace placeholder operational assumptions with dated regional quotes before any real-money pilot.
