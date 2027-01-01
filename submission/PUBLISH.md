# Publishing kit

Nothing here has been published. Each step needs the owner. Deadline: February 28, 2027, 11:59 PM UTC.

Prepared folders (local only, not in git) are in `data/review/deploy/`:

| Folder | What it is |
|---|---|
| `pages/` | The website, ready to upload |
| `kaggle/` | The notebook and its settings file |
| `github/` | A clean copy of the project, without data or the old video |

They are copies made on January 1, 2027. After any later change, copy `app/` and the notebook again.

## 1. Website (Cloudflare Pages)

Either drag the `pages/` folder into Cloudflare's dashboard (Workers & Pages, create, Pages, upload assets), or:

```
npx wrangler@4.176.0 login
npx wrangler@4.176.0 pages deploy data/review/deploy/pages --project-name=ai-fur-raiser --branch=main
```

Then check the live address: `node tests/browser_check.mjs --base-url <address>`, and open it on a real phone.

## 2. GitHub

The existing repository uses SHA-256 objects.

1. Read `github/HANDOFF.md`, `github/PROGRESS.md` and `github/docs/` and remove any working note you do not want public. Some scripts contain the path `D:/petfinder-ai-fur-good`; no user name, email or key was found.
2. Clone the repository into an empty folder and create a branch from `main`.
3. Remove the tracked files there, copy in everything from `github/`, and commit.
4. Push the branch and open a pull request into `main`. Do not force-push.

## 3. Kaggle notebook

1. In `kaggle/kernel-metadata.json`, replace `YOUR_KAGGLE_USERNAME`.
2. Accept the rules of both PetFinder competitions in your Kaggle account, or the data will not attach.
3. Run `kaggle kernels push -p data/review/deploy/kaggle` (or upload the notebook on the website). GPU and internet on.
4. Keep it private until a full run finishes, then make it public. It has not yet been run on Kaggle.

## 4. Video

Follow `VIDEO_SCRIPT_V2.md`. The old `media/walkthrough.mp4` and screenshots show an earlier version of the app, so do not use them.

## 5. Writeup and submission

1. In `writeup.md`, replace the four "link pending" lines with the real links, and remove the reference to `walkthrough.mp4`.
2. Keep it at 1,500 words or fewer.
3. On the competition's Writeups tab, paste it, attach the video, the notebook, the live link and a cover image, and press **Submit**. A saved draft is not judged.
