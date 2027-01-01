# Browser, Model & Fundraising Hardening Plan (Status Record)

> History, December 19. The app is now English only and has a light and dark toggle; `HANDOFF.md` gives the current state.

Updated December 19, 2026. Documents implemented safeguards verified by [tests/test_app_logic.mjs](../tests/test_app_logic.mjs) and [tests/browser_check.mjs](../tests/browser_check.mjs). This is a competition-only simulated prototype; server-side items below describe future boundaries only if pursued as a real service.

## 1. Completed Client-Side Hardening (18 Full Controls)

| Area | Control Implemented | Verified By |
|---|---|---|
| **Network & Privacy** | Strict CSP (`default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'`), `no-referrer` policy, zero external fonts/requests | `tests/browser_check.mjs` |
| **Download & Performance** | Consent dialog before optional photo/WASM download, live progress bar + cancel button, Web Worker off-thread inference (`photoWorker.js`), `cache: 'no-cache'` asset revalidation | `tests/browser_check.mjs` (`6x` CPU throttle `< 400 ms` longest task) |
| **Image Safety** | MIME + 10 MB size guard (`validateImageFile`), header-only `imageSize()` rejecting `>50 MP` before decode, `16 MP` iOS Safari canvas cap, `pixelSpread()` blank-image refusal, Mahalanobis out-of-range detector (`out_of_range`) | `tests/test_app_logic.mjs`, `tests/browser_check.mjs` |
| **Graceful Degradation** | Separate risk-model vs. photo-settings loading, retry button on failure, WebAssembly SIMD feature detection (`SIMD_TEST`) hiding photo upload on unsupported browsers | `tests/browser_check.mjs` |
| **Model Misuse Guards** | Rounded risk output (`about XX%`), human-review flags (`reviewReasons`) when photo/video counts shift estimate `>10` points or goal `>RM 2,500`, weak-subgroup accuracy notes (`WEAK_GROUPS`: no-photo, Chinese, Malay), unrecognised text coverage warning (`describeText`) | `tests/test_app_logic.mjs`, `tests/browser_check.mjs`, `tools/verify_run.py` |
| **Input & Link Hygiene** | Explicit blank-box rejection (`parseAmount`, `validateProfileInput`), age unit conversion (`months` / `years`) with word confirmation (`ageInWords`), versioned `#pet=` deep-link migration (`v1 → v2`), contact patterns (`cleanShownText`) are hidden on screen and block link copying; patterns miss some forms, unverified-link banner, `hashchange` handling | `tests/test_app_logic.mjs`, `tests/browser_check.mjs` |
| **Simulated Pledge Integrity** | Integer `sen` accounting (zero float rounding drift), goal/cap conservation across all payment methods, profile/cost lock after first pledge, sliding-window rate limiter (`5` pledges/min + `2 s` cooldown in `checkPledgeRateLimit`) | `tests/test_app_logic.mjs`, `tests/browser_check.mjs` |
| **Accessibility & language** | WCAG AA `>= 4.5:1` contrast across all 5 views (Start, Help a pet, For rescuers, For sponsors, Running costs), full `Tab` keyboard reachability + visible focus outlines, phone viewport (`390×844`) zero horizontal overflow, expandable donor milestones, local draft save/clear (`fur-raiser-draft`), the app is currently English-only | `tests/browser_check.mjs` |

## 2. Future Real-Service Boundaries (4; Outside Competition Prototype Scope)

These cannot be enforced purely inside a static browser tab and are disclosed honestly in the app UI and Writeup:

1. **Real-Money Payments & Ledger Reconciliation:** Browser storage resets on reload. Production needs a verified payment gateway (e.g., Billplz webhook via serverless Worker), server-side idempotency keys, bank payout reconciliation, refund/dispute handling, and audited ledgers.
2. **Rescuer & Shelter Identity Verification:** Shared `#pet=` links are intentionally unverified. Production requires KYB/identity onboarding, veterinary invoice verification for large goals (`>RM 2,500`), and abuse appeals.
3. **Hardened Anti-Bot & Fraud Defense:** Client-side rate limits (`5/min`, `2 s` cooldown) can be bypassed in DevTools. Production requires server-side IP/device throttling, anomaly monitoring, and CAPTCHA/challenge escalation on suspicious bursts.
4. **Cross-Browser & Human Review:** Automated tests run on headless Chrome (Windows & Ubuntu CI). Firefox, Safari/iOS devices, and consented human usability testing ([docs/USABILITY_PROTOCOL.md](USABILITY_PROTOCOL.md)) remain open before live launch.
