# Publishing kit

Deadline: February 28, 2027, 11:59 PM UTC. Organizer entry and team-merge cutoff: February 21, 2027.

Status on January 1, 2027:

| Item | Status |
|---|---|
| GitHub `rebuild` branch | Pushed. `main` is unchanged |
| Kaggle notebook | Ran to completion (version 3). Still private |
| Website | Not deployed |
| Video | Not made |
| Writeup | Not submitted. Four links pending |

The website folder is `data/review/deploy/pages/` (local only, not in git). It is a copy of `app/`. After any later change to `app/`, copy it again. The `github/` folder beside it is out of date, so do not use it.

## 1. Website (Cloudflare Pages)

Either drag the `pages/` folder into Cloudflare's dashboard (Workers & Pages, create, Pages, upload assets), or:

```
npx wrangler@4.176.0 login
npx wrangler@4.176.0 pages deploy data/review/deploy/pages --project-name=ai-fur-raiser --branch=main
```

Then check the live address: `node tests/browser_check.mjs --base-url <address>`, and open it on a real phone.

## 2. GitHub

The repository uses SHA-256 objects.

1. On the `rebuild` branch, read `HANDOFF.md`, `PROGRESS.md` and `docs/`. They are already public there. Remove any working note you do not want in `main`.
2. Open a pull request from `rebuild` into `main` and merge it. Do not force-push.
3. Do not push the local `rebuild` branch. Its history holds a copy of a competition page that must stay local.

## 3. Kaggle notebook

The private notebook is `rishirajasekhar/ai-fur-raiser-model`. Open it on Kaggle, check that version 3 shows as complete, and set its visibility to public.

Its scores match the local ones (ROC-AUC 0.6942 profile only, 0.7188 with photo). Calibration error is 0.0114 against 0.0111 locally. The writeup's 0.011 covers both.

## 4. Video

Follow `VIDEO_PROMPT.md` (prompt, shot list and script) or `VIDEO_SCRIPT_V2.md`. Keep it under 3 minutes. The old `media/walkthrough.mp4` and screenshots show an earlier version of the app, so do not use them.

## 5. Writeup and submission

1. In `writeup.md`, replace the four "link pending" lines with the real links, and remove the reference to `walkthrough.mp4`.
2. Keep it at 1,500 words or fewer.
3. On the competition's Writeups tab, paste it, attach the video, the notebook, the live link and a cover image, and press **Submit**. A saved draft is not judged.
