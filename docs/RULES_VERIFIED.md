# Competition rules, checked against Kaggle

Source: the official Kaggle competition pages, read through the Kaggle API on December 16, 2026.
The organizers can change dates, so check the Timeline page again before submitting.

| Topic | What the rules say |
|---|---|
| Deadline | February 28, 2027, 11:59 PM UTC. Winners expected April 30, 2027 |
| Entry | One Writeup per team, up to 1,500 words. It can be edited and resubmitted until the deadline. Drafts are not judged |
| Team size | Up to 5 |
| Required | Cover image, product screenshots, YouTube video of 3 minutes or less, public Kaggle notebook that runs end to end, live project link, public GitHub repository |
| Rubric | Data science 30, impact 30, functionality and UX 20, operating cost 10, writeup and video 10. Each is graded 0 to 4 |
| First screening | Judges pick a Top 100 from the demo videos, then score those entries |
| Prizes | Main track $20,000, $10,000 and $5,000. Category awards of $5,000 each: Budget Deployment, Community Engagement, Premium Feature |
| Pretrained models | Allowed, as are external data and tools, if reasonably accessible to all participants |
| Winner's license | OSI-approved license for code (MIT qualifies) and CC BY 4.0 for documentation |
| Data use | Non-commercial use, the competition, research and education |
| Data sharing | **Do not publish or redistribute the competition data** to people outside the competition |
| PetFinder.my | No scraping, crawling or automated requests to the live site. No copying of live listings |
| Payments | Simulated or sandbox payments are fine. The writeup must say which parts are simulated |
| Code sharing | No private sharing of competition code outside the team |

## What this changes in our work

- The pretrained photo model may be tested.
- The app must not ship the dataset's full breed table. The model will use a small set of breed groups, and the app will ship only the menu choices that model needs.
- The public notebook must not print dataset rows, and `data/` must stay out of Git.
- A top grade asks for "strong quantitative validation", a "reliable live system on new inputs" and "realistic cost numbers". Untested heuristics are named as a reason for an average grade, so the hand-set photo tips and unsourced care costs must be replaced.
- The video decides the first cut. It must clearly show the system working.
