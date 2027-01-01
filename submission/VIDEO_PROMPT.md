# Prompt for making the demo video

Record the screen clips yourself first (list below), then paste everything under "Prompt" into your video tool with the clips attached. A video generator cannot operate the website, and invented screens would misrepresent it.

## Clips to record (real site, 1920 x 1080, browser zoom 100%)

Answer **Yes** to the graphics question. Press **a clear picture** once beforehand, press **Download and check**, and wait for the rating, so the photo check is already downloaded. Record in the same browser without clearing its data.

**Recording settings**

- Record the screen with a screen recorder such as OBS at a constant 30 fps, 1920 x 1080. Do not stitch screenshots together, and do not change the frame rate afterwards.
- Turn on the browser's hardware acceleration, plug in the computer, and close other heavy programs.
- Move the mouse and scroll slowly and evenly. Play each clip back and re-record it if the pet or the scrolling stutters.
- Keep something happening. Trim any stretch where nothing moves for more than 3 seconds.

| Clip | What to do |
|---|---|
| C1 | Start page: rest on Max, pet him, show "How this raises money" |
| C2 | Press **Preview a RM 20 gift**, scroll to the top, open **How we know** |
| C3 | Scroll through **Care plan & your gift**, press **Give (practice)** on food |
| C4 | **Follow the money**, **Reviewer: approve**, **Add a sample receipt** |
| C5 | **Send this to someone**: show the share buttons and campaign code |
| C6 | **For rescuers**: new blank pet, fill a few fields, **a clear picture**, wait until **Photo popularity** shows a rating (not "Scoring..."), press **4. Calculate care plan**, wait until **Care goal** shows an amount, then rest on the amount and on **Why this number?** for 3 seconds each |
| C7 | **For sponsors**: change **Who goes first**, open **How we tested these choices** |
| C8 | **Running costs**: move the sliders, show the browser and server comparison |
| C9 | Start page at phone width |

## Prompt

```
Make a product demonstration video for a hackathon entry. It must be AT MOST 2 minutes 58 seconds.

PROJECT
AI Fur-Raiser, an entry in "PetFinder.my - AI Fur Good" on Kaggle. It is a digital fundraising
system for the care of rescued pets waiting for a home. It is not an official PetFinder.my service.

AUDIENCE
Competition judges. They shortlist entries from the video. They judge data science and modelling (30%),
impact and viability (30%), working function and user experience (20%), operating cost and margin (10%),
and writeup and video (10%). Flashy editing earns nothing. Clarity and honesty matter.

WHAT THE WEBSITE DOES
- Start: one pet, one gift. Shows what an amount pays for, and the four steps from care plan to receipt.
- Help a pet (donor page): the pet's story, an estimate of waiting over 30 days with its reasons, a care
  plan split into named needs (food, vaccination, deworming, spay or neuter, treatment), practice gifts,
  an optional 50% sponsor match, the payment fee, money held until a sample receipt, a person's review
  for higher-risk claims, and share tools (signed link, WhatsApp text, pet card, listing add-on).
- For rescuers: a short form creates the care plan; costs can be edited; an optional photo check runs on
  the visitor's device and gives a low, typical or high popularity rating and photo tips; an optional
  100-day outlook; currency can be changed.
- For sponsors: shares one fund across several pets under different rules, filters by animal and care,
  and downloads the result as a file.
- Running costs: costs and break-even for running in the browser compared with a rented server.
The pets are 3D models drawn by the site. All payments are simulated. Nothing is verified.

HOW TO BUILD IT
- Use ONLY the attached screen recordings C1 to C9 for anything that shows the product. Do not generate,
  redraw or imitate any screen, number, person, testimonial, logo or animal.
- You may add: a calm narration voice, burned-in English subtitles matching the narration, short plain
  captions, simple highlights or zooms that point at what is being said, and quiet licence-cleared music
  under the voice.
- LAYOUT: never cover the product with text. In every product scene, scale the recording to 1707 x 960,
  centre it at the top, and put subtitles only in the 120 pixel solid band below it. Short captions and
  clip labels go in that band too.
- SMOOTHNESS: export at a constant 30 fps. Do not drop, duplicate or interpolate frames to change speed.
  No product shot may sit still for more than 3 seconds: trim it, or zoom slowly on what is being said.
- RESCUER SCENE (C6): the shot must end with a care goal amount, a photo popularity rating and the
  reasons visible. If the clip shows a dash or "Scoring...", stop and ask for a new clip.
- Do not export while any [BRACKETED] placeholder is left. Stop and ask for the missing value.
- Title and end cards: plain text on a solid background.
- No photos from PetFinder.my or its datasets. No PetFinder.my branding presented as endorsement.
- Do not add claims, figures or results that are not in the script below. Read the script exactly.

SCRIPT (time | clip | narration)

0:00 | C1 | A rescued pet can wait months for a home. Food and vet bills do not wait. AI Fur-Raiser helps a
rescuer raise that money with one link.

0:11 | C2 | Max is a made-up senior dog with a hurt leg. His donors see his story and the chance that he
waits over a month, with the reasons. It is an estimate, and it can be wrong.

0:26 | C3 | His care is split into named needs. I give twenty ringgit for food. A sponsor adds ten, the
fee is thirty sen, and the platform takes nothing. This is practice money.

0:39 | C4 | The money is held. Max is injured, so a person checks the claim. Then a receipt releases only
what it covers.

0:49 | C5 | The rescuer shares a signed link that shows if anyone changed it.

0:54 | C6 | A rescuer fills in a short form and gets a priced care plan. The photo check runs on their own
device, so the picture is never uploaded.
(The finished care goal must be on screen when the words "priced care plan" are spoken.)

1:06 | caption card over C6 | The risk model learned from 14,993 past listings. It was always tested on
rescuers it had not seen. It scores 0.694 on ROC-AUC, against 0.674 for logistic regression and about
0.5 for guessing. Its calibration error is about 0.01. Adding the photo raises the score to 0.719.
(Do not hold a still chart. Bring in one bar at a time, each as its number is spoken, on a plain
background.)

1:29 | C7 | Sponsors decide who goes first. Of the ten percent rated most at risk in past data, 81.5
percent had waited over a month, against 57 percent when choosing the oldest first. Funding the highest
risk first funds fewer plans in full, so no rule wins on everything.

1:47 | C8 | The models run in the browser, so there is no model server to rent. A rented server, on our
assumed price, would cost 210 ringgit a month per thousand users.

1:59 | C8 | Who pays? Donors and sponsors. If two visitors in a hundred give twenty ringgit, a thousand
visitors raise about 394 ringgit after fees. At half a percent and ten ringgit, only 49. These are
scenarios, not results.

2:17 | C9 | The limits: payments are simulated. Nobody has checked these pets. No real rescuer or donor
has tried it. The model misses most long waits among solo kittens, and it is untested outside Malaysia.

2:33 | C9 | Next: a server to verify rescuers and receipts, real payments, and a test with real users.

2:42 | end card | AI Fur-Raiser. One link from a care need to a receipt.
End card text: live site: ai-fur-raiser.pages.dev | code: github.com/rishi12102005/petfinder-ai-fur-raiser- |
notebook: kaggle.com/code/rishirajasekhar/ai-fur-raiser-model | All pets are fictional. No real money moves. Narration: synthetic voice.

CHECK BEFORE EXPORTING
Length under 2:58. Every number matches the script. Every product shot comes from C1 to C9.
Text readable on a phone. Subtitles match the voice. No subtitle or label covers the product.
The rescuer scene shows the amount, the rating and the reasons. No still shot longer than 3 seconds.
No square brackets anywhere on screen. Constant 30 fps. Export 1080p MP4.
```

## Before you upload

- Publish the site, merge the code and make the notebook public first, so the links work. The live site is https://ai-fur-raiser.pages.dev.
- Open both links in a private window to check them.
- Watch the whole export once with sound: check smoothness, voice, and that subtitles match.
- If you use your own voice, remove "Narration: synthetic voice".
- If you test with people first, replace the sentence "No real rescuer or donor has tried it" with exactly what happened.
- Use a voice, music and tool whose licence allows public, commercial use without a watermark.
- YouTube description: say that AI tools were used, that the pets are fictional and that no real money moves.
