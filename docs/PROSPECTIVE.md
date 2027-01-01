# Prospective adoption evaluation

Use authorized records in a private directory outside the published site. This is an offline importer, not visitor tracking. It never sends data anywhere. Do not publish snapshots, raw events, features, profile descriptions or photos. Preserve a consistent pseudonymous ID scheme across development and evaluation. The tool checks exact PetID and RescuerID overlap with training. An ID remap, relisting or another account can defeat that check. Have the data provider check historical identity and overlap before evaluating. A new validation cohort should contain new rescuers and new listings.

## Freeze before outcomes

Capture one JSON object per line when a listing goes live. Supply timezone-aware ISO timestamps. Age is in months. Follow the same label codes as app/models/labels.json. Remove personal names and contact details from descriptions at ingestion. Name refers to the pet. The following is an illustrative record. Use actual publication timestamps and contemporaneous features for real evaluation.

~~~json
{"PetID":"sample-123","RescuerID":"shelter-456","published":"2026-12-27T10:00:00Z","snapshot":"2026-12-27T10:00:00Z","profile":{"Name":"Demo","Description":"Friendly dog","Type":1,"Age":24,"Breed1":20,"Breed2":0,"Gender":1,"Color1":1,"Color2":0,"Color3":0,"MaturitySize":2,"FurLength":1,"Vaccinated":1,"Dewormed":1,"Sterilized":1,"Health":1,"Quantity":1,"Fee":0,"State":41336,"VideoAmt":0,"PhotoAmt":1}}
~~~

Run from the project root. Use a unique snapshot file for each new batch.

~~~text
python tools/prospective.py freeze listings.jsonl frozen.jsonl --photos private_photos
~~~

Omit --photos for a profile-only cohort. Otherwise include the actual lead JPEG named PetID-1.jpg for every listing with at least one photo. Build the V3 preview first. The tool records the website profile score and, when enabled, both optional photo scores. Missing-photo listings retain their profile score. It uses the browser model artifacts with the notebook photo preprocessing and Python ONNX Runtime. Preserve the snapshot in read-only storage with an externally recorded timestamp and digest. Local timestamps alone cannot certify independence. The importer accepts publication snapshots less than one day old. Exclude records where the outcome was known before prediction.

## Follow-up

Maintain events.jsonl using the same PetID. Use unique event IDs per listing, stable pseudonymous visitor IDs for visits and boolean verified flags assigned by a trusted upstream service after bot and duplicate checks. An empty file is allowed. Missing telemetry is not evidence of zero demand. Flag instrumentation outages separately. Only verified activity from the first seven days is counted. Event kinds are impression, visit, inquiry and reply.

~~~json
{"PetID":"sample-123","event_id":"event-1","kind":"visit","visitor":"visitor-1","verified":true,"at":"2026-12-28T10:00:00Z"}
~~~

Supply one outcomes.jsonl record per frozen listing. Allowed statuses are active, adopted, withdrawn and unknown. Use event_at for adoption or withdrawal. observed is the last verified follow-up time.

~~~json
{"PetID":"sample-123","status":"adopted","event_at":"2027-01-29T10:00:00Z","observed":"2027-01-30T10:00:00Z"}
~~~

~~~text
python tools/prospective.py evaluate frozen.jsonl outcomes.jsonl events.jsonl day7.jsonl --coverage coverage.jsonl
~~~

An adoption on or before day 30 is a short wait. A confirmed active listing beyond 30 days is a long wait. Early withdrawals, unknown outcomes and incomplete active follow-up are excluded and counted. Review exclusion rates before interpreting results. The feature output contains the outcome y for supervised learning. Never use y, PetID or RescuerID as predictive features. Split by rescuer and publication date before fitting a future day-seven model. Compare only against the same still-active day-seven cohort. The current day-seven report measures the original frozen score on that subset.

## Decision

Keep the score threshold at 0.5 for the primary comparison. Report all eligible listings, missing photos, precision, recall, calibration and rescuer-level uncertainty. Compare against the existing profile and optional photo models. Keep the prospective test cohort out of training and threshold selection. Additional cohorts will be required after any model selection on these results.

## Day-seven engagement comparison

For new batches, the evaluator now carries publication time, observation time and the frozen model fingerprint into the private day-seven file. Use only records with reliable complete first-week telemetry. Regenerate legacy day-seven files from the original frozen inputs before combining batches. Preserve the same pseudonymous identifiers.

Choose a calendar cutoff before inspecting outcomes. Example for a future cohort with two completed time periods:

~~~text
python tools/day7_engagement.py 2027-06-01T00:00:00Z early-day7.jsonl later-day7.jsonl --export week-model.json
~~~

The comparison trains only on records observed before the cutoff. The later test period excludes rescuers seen in any earlier batch, including those whose outcomes were not yet available. Both periods must contain both classes. The original listing score, score-only recalibration and activity model are compared on the same test listings. Features include log counts, inquiries per unique visitor and replies per inquiry with denominator smoothing. Outcomes and IDs are excluded from the design matrix. Synthetic tests verify operation only. This tool neither collects live user data nor manufactures missing engagement.
