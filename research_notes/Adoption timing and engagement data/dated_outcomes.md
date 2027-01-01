# Adoption timing data: dated outcomes (second pass)

Compiled 31 December 2026. This pass adds to `research_notes/Pet adoption datasets and evidence/adoption_datasets.md`. No request was made to petfinder.my, no account was created, no form or message was sent, and no dataset file was downloaded (metadata APIs, web pages and two sample records from San Jose only). Page contents were extracted by an automated fetch tool, so re-check any figure or quotation before relying on it.

Tags: **NEW** (not in the earlier notes), **UPDATED** (earlier gap closed or detail added), **PREVIOUSLY COVERED** (pointer only).

Clock: every government table below measures **intake to outcome**, not listing publication to adoption.

## Which open-data portals publish dated per-animal records under a commercial-use licence?

### Takeaway
The best verified additions are San Jose (CC0, columns and row counts now confirmed, about 61,000 rows) and, for timing only, LA County PawStats and several Dallas tables, which have the right fields but no stated licence. No new openly licensed source gives a listing-to-adoption clock.

### Cited Findings

#### Usable licence, dated intake and outcome
- **UPDATED, San Jose.** Licence "CC0" (cc-zero). Six CSV files: FY21-22 14,127 rows (2.5 MB); FY22-23 9,717 (1.8 MB); FY23-24 11,609 (2.1 MB); FY24-25 10,605 (1.9 MB); FY25-26 10,739 (2 MB); FY26-27 4,527 (859 KB). The six sum to 61,324. — [San Jose dataset page](https://data.sanjoseca.gov/dataset/animal-shelter-intake-and-outcomes)
- **UPDATED, San Jose columns** (checked in the FY25-26 file only; the other five were not inspected). AnimalID, AnimalName, AnimalType, PrimaryColor, SecondaryColor, PrimaryBreed, Sex, DOB, Age, IntakeDate, IntakeCondition, IntakeType, IntakeSubtype, IntakeReason, OutcomeDate, OutcomeType, OutcomeSubtype, OutcomeCondition, Crossing, Jurisdiction, LastUpdate. Dogs and cats both appear in the sample. There is no description, photo, view or enquiry field. — [San Jose datastore sample](https://data.sanjoseca.gov/api/3/action/datastore_search?resource_id=b5685bcd-7f85-40a4-92c6-62e461d043d3&limit=2)
- **NEW, City of Gold Coast "Animal Pound Statistics"** appears in search results with a Creative Commons Attribution 3.0 Australia licence, covering cats, dogs and livestock impounding. Granularity, dates and fields were not verified (the metadata API returned HTTP 403). — [data.gov.au](https://data.gov.au/data/dataset/animal-pound-statisitics)
- **NEW, Hugging Face Austin copy.** `open-data-benchmarks/austin-animal-shelter-outcomes-dataset`, tagged CC BY 4.0, about 7.1 MB, 100K to 1M rows. It is a re-packaging of city data, so prefer the city source. — [Hugging Face API](https://huggingface.co/api/datasets/open-data-benchmarks/austin-animal-shelter-outcomes-dataset)
- **PREVIOUSLY COVERED:** Austin legacy (Public Domain), Long Beach (CC BY 4.0), haileycheng four-city bundle (CC BY 4.0 per card), Protopopova on Zenodo (CC0), Taiwan 85903. See `adoption_datasets.md`.

#### Right fields, licence missing or unclear
- **UPDATED, LA County "Animal Care PawStats Data".** 13 fields: Facility, Animal ID, Animal Type (dogs, cats, others), Animal Breed, Impound No, Admission FY, Intake Type, Intake Group, Outcome FY, Outcome Type, Outcome Group, Intake Date, Outcome Date. The metadata licence field is null. The earlier notes recorded 275,794 rows from a search snippet only; the count was not confirmed here. No description or photo field. — [LA County metadata](https://data.lacounty.gov/api/search/v1/collections/dataset/items?q=animal%20pawstats)
- **NEW, Dallas FY2023-2027 (uyte-zi7f).** No licence field. Attribution "Dallas Animal Services". About 132,808 rows (inferred from column value counts). Intake_Date starts 1 October 2023; the maximum is 2920-05-05, a data-entry error. — [Dallas view metadata](https://www.dallasopendata.com/api/views/uyte-zi7f.json)
- **NEW, further Dallas fiscal-year tables:** 2014-15 (4j5h-8vay), 2015-16 (bg5d-mj5u), 2016-17 (sjyj-ydcj), 2019-20 (7h2m-3um5) and an inventory table with "Animal Stay Days" (qgg6-h4bd). These have intake and outcome fields and no licence listed. A 2018-19 table (kf5k-aswg) also exists, but its column list was truncated. — [Socrata catalogue](https://api.us.socrata.com/api/catalog/v1?q=animal+shelter+adoption+outcome&only=datasets&limit=60)
- **UPDATED, Sonoma (924a-vesw) and Norfolk (vfm4-5wv6)** still list no licence in the catalogue. Sonoma columns include Size, Days in Shelter and Date Of Birth. Norfolk columns are Intake Date, Outcome Date, Outcome Type, Intake Type, Animal ID, breed, colour, sex, age and name. — [Socrata catalogue](https://api.us.socrata.com/api/catalog/v1?q=animal+shelter+adoption+outcome&only=datasets&limit=60)
- **NEW, Edmonton "Animals Admitted to the Animal Care & Control Centre".** Licence "See Terms of Use". Columns: Age, Colour, Primary Breed, Animal Type, Gender, Received Date, FSA, Source. There is no outcome date, so it cannot give time to adoption. — [Socrata catalogue](https://data.bloomington.in.gov/api/catalog/v1?q=animal&only=datasets)
- **UPDATED, Los Angeles "Animal Services Intake Data"** (seen only as a snippet before) is listed as CC0 and has an intake date only. — [Socrata catalogue](https://data.bloomington.in.gov/api/catalog/v1?q=animal&only=datasets)

#### Australia, UK and Asia outside the US
- **NEW, Victoria (Australia)** publishes annual shelter and pound outcome data (intake, reclaimed, rehomed, died) as dashboards and Excel files for 2023 and 2024. Search results did not show per-animal rows or a licence. — [Agriculture Victoria](https://agriculture.vic.gov.au/livestock-and-animals/animal-welfare-victoria/domestic-animals-act/animal-fate-data-set)
- **NEW, South Australia "Dogs and Cats Online Data"** annual releases exist on data.gov.au; granularity and whether they record adoption were not checked. — [data.gov.au 2024-2025](https://www.data.gov.au/data/dataset/dogs-and-cats-online-data-2024-2025)
- **NEW, Rochdale (UK) "Stray Dog Information"** reports strays collected, rehomed and euthanised; licence and granularity not checked. — [data.gov.uk](https://www.data.gov.uk/dataset/stray-dog-information)
- **NEW, Shelter Animals Count foster-based rescue report:** 40,492 animals (18,954 cats, 21,538 dogs) from 107 organisations, January 2023 to December 2024, with animal-level intake, outcome and length of stay. This is a report; no open row-level release or licence was seen. — [report](https://www.shelteranimalscount.org/wp-content/uploads/National-Trends-in-Foster-Based-Rescue-Operations_FINAL-2.pdf)

#### Portals queried that returned nothing usable
- Montreal CKAN `package_search?q=animaux+adoption`: zero results. — [Montreal API](https://donnees.montreal.ca/api/3/action/package_search?q=animaux+adoption&rows=10)
- open.canada.ca `package_search?q=animal+shelter+adoption`: no pet records in the part read (first 100,000 of about 271,000 characters). — [open.canada.ca API](https://open.canada.ca/data/api/3/action/package_search?q=animal+shelter+adoption&rows=20)
- Figshare dataset search for shelter dogs, adoption and length of stay: no shelter-animal datasets in the returned list. — [Figshare API](https://api.figshare.com/v2/articles?search_for=shelter%20dogs%20adoption%20length%20of%20stay&item_type=3&page_size=30)
- Zenodo dataset title search for shelter dogs or cats: three records, only one with length of stay (Protopopova, already covered). The others are a shelter-cat behaviour study (10.5281/zenodo.3748016, CC BY 4.0) and state-level aggregate counts (10.5281/zenodo.24297214, CC BY 4.0), neither with adoption dates. — [Zenodo API](https://zenodo.org/api/records?q=title%3A%28shelter+AND+%28dogs+OR+cats%29%29&type=dataset&size=20)
- One combined search for data.gov.sg, data.gov.hk, data.gov.my and Japan found no per-animal adoption dataset, only guidelines and aggregate figures. — [Hong Kong LegCo paper](https://app7.legco.gov.hk/rpdb/en/uploads/2025/ISSH/ISSH32_2025_20250918_en.pdf), [Japan working paper on prefecture totals](https://www.waseda.jp/fpse/winpec/assets/uploads/2026/12/E2618.pdf)

### Inferences
- San Jose is now safe to use for duration baselines. The sample rows show return-to-owner outcomes, so filter to adoption outcomes and treat other outcomes as competing risks.
- Dallas and LA County add volume but not licence certainty. "No licence listed" should be treated as unclear, not open.
- None of these tables can add rows to the PetFinder.my training set; they share only species, age, sex, breed and colour.

### Gaps
- Portal terms-of-use pages for Dallas, LA County, Sonoma, Norfolk and Edmonton were not read, so a portal-wide licence may exist and was not found.
- Not re-checked in this pass: Austin's current tables, Louisville terms, a Montgomery County outcomes table, Riverside, and start years for Long Beach and Sonoma.
- Harvard Dataverse search returned HTTP 429. Dryad and OSF were only reached through web search. EU national and city portals (for example Italy, Spain, France, Germany) were not searched.
- The Socrata and Zenodo result pages were truncated by the fetch tool, so later entries were not seen.

## Which sources have descriptions, photos, views, enquiries or poster history per animal?

### Takeaway
No openly licensed dataset found has descriptions or photos linked to an adoption date. The best lead is South Korea's national abandoned-animal API (unrestricted licence, per-animal photo and trait text, adoption recorded as a status), but no adoption date field was found; it would need repeated polling or confirmation of its response fields.

### Cited Findings

#### South Korea national abandoned-animal API (NEW)
- Licence, verbatim: "이용허락범위 제한 없음" (no restriction on use). Free; update cycle real-time. The portal page lists request parameters only (including a service key), not response fields. — [data.go.kr 15098931](https://www.data.go.kr/data/15098931/openapi.do)
- The service is `abandonmentPublicService_v2`; a third-party listing says it needs a free data.go.kr key and returns up to 8 photos, breed, sex, age, weight, neuter status, colour and shelter contacts. This comes from a search summary of third-party pages, not official documentation. — [Apify listing](https://apify.com/marielise.dev/shelter-pet-finder)
- A developer's analysis of about 3,247 dog records reports a free-text trait field `specialMark` and photo URLs on openapi.animal.go.kr. — [PawMatch pull request](https://github.com/chodragon04/PawMatch/pull/4)
- Status field `processState` carries the outcome in the form 종료(…), with a separate `endReason` text. The developer says most closed notices are adoption, return, release or donation rather than death. The only date-like field named there is `noticeEndAt` (the app's own name), with no statement that it is a closure date. — [nyanggonggo pull request](https://github.com/bluel00/nyanggonggo/pull/42)
- A second project's samples show `desertionNo`, `happenDt` (intake date, YYYYMMDD) and `processState` `종료(입양)` ("ended, adoption"). It names no closure or adoption date field. In one case the author looked up a record by its number, confirmed it had closed by adoption at 08:50 on 3 November, and found it no longer in the protected list. — [re-bom pull request 13](https://github.com/lemin37-dev/re-bom/pull/13)
- One ingestion team names `desertionNo` (record ID), `processState` and `updTm`, names no outcome-date field, infers closure when a notice disappears from the protected list, and records that date ranges over 1,096 days return no results. It treats `updTm` as reference only. — [re-bom pull request](https://github.com/lemin37-dev/re-bom/pull/4)

#### Other sources with text or photos
- **NEW, King County "Lost, found, adoptable pets" (yaai-7frk).** Licence "Public Domain"; 327 rows; dates 23 October 2020 to 26 April 2022; 144 lost, 137 found, 46 adoptable. Has Image (petharbor.com URL), image_alt_text, Memo, Temperament, Link, Date and Date_Type. There is no outcome date, and the sample Memo is intake boilerplate, not a profile description. — [King County view metadata](https://data.kingcounty.gov/api/views/yaai-7frk.json)
- **PREVIOUSLY COVERED, Montgomery County Adoptable Pets:** intake date and URL, no description or photo column.
- **NEW, `meganariley/shelter-dogs` (Hugging Face).** About 49,000 US dog listings tagged MIT, with description, breed and trait fields, posting date, and columns named photos, published_at, status_changed_at and status. The card page shows it was collected from the PetFinder.com API; sample rows date from September 2019. `quocnam1012/shelter-dogs` is a copy. — [dataset card](https://huggingface.co/datasets/meganariley/shelter-dogs), [Hugging Face search](https://huggingface.co/api/datasets?search=shelter&limit=100&full=true)
- **UPDATED, Taiwan 85903.** Licence, verbatim: "Open Government Data License, version 1.0". The page has no note on historical or closed records and does not define the status values. — [data.gov.tw](https://data.gov.tw/en/datasets/85903)
- **UPDATED, PetRescue profile-text study** ("Descriptive Texts in Dog Profiles Associated with Length of Stay Via an Online Rescue Network"). This is the only study found linking listing text to length of stay. Its data are not open: "Data are available on request from PetRescue, as the owner and guardian of the data," "for researchers who meet the criteria for access to confidential data." — [MDPI](https://www.mdpi.com/2076-2615/9/7/464)
- **PREVIOUSLY COVERED:** PetFinder.my 2019 (text, photos, rescuer ID, speed class), Rehome (profile views, not public), PetRescue (not public). See `adoption_datasets.md`.

### Inferences
- The Korean API could support an intake or notice-to-adoption label by polling over time and recording when the status changes. That is a data-collection project with a date error equal to the polling gap, and the clock would be notice date to adoption, not online listing to adoption. It also needs a registered key, which was not requested.
- `meganariley/shelter-dogs` should not be used: it has no confirmed adoption date, the uploader's MIT tag does not establish rights over PetFinder.com API content, and it appears to be a single 2019 snapshot (status_changed_at on adoptable listings would not be an adoption date).
- No source found offers page views, enquiries or poster history under an open licence. This matches the earlier pass and the project screen of 70 Kaggle and Hugging Face identifiers in `docs/REAL_ENGAGEMENT_SEARCH.md`.

### Gaps
- Official response fields for the Korean API, including whether any closure or adoption date exists, were not seen. The full API guide document on data.go.kr is the next thing to read. Photo rights for shelter-uploaded images were also not checked beyond the portal's licence line.
- How far back closed Korean records remain retrievable is unknown.
- Whether the Taiwan API ever serves closed or adopted records remains untested.

## What did the earlier US shelter transfer test cover?

### Takeaway
It tested a model trained on Sonoma County adoptions using only species, age and black/white colour, plus a separate ASU foster-dog experiment. Both transferred poorly; the Sonoma test did not use text, photos, breed, size or sex. The document does not list the ASU features beyond "animal characteristics", and no listing-to-adoption source was tested.

### Cited Findings
All from [docs/EXTERNAL_TRANSFER_DEC29.md](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md) (dated 29 December 2026):
- A gradient booster learned from 7,415 eventual adoptions in Sonoma and was evaluated on 12,760 Malaysian listings: AUC 0.52628 alone, against 0.73128 for the V9 model and 0.73091 for a 10% blend. Accuracy was 49.47%, 67.40% and 67.10% respectively.
- Sonoma's own temporal test reported AUC 0.7185 (profile), 0.7093 (intake) and 0.7231 (intake and historical activity).
- The ASU Dataverse experiment used 1,188 adopted dogs from 19 shelters, with total in-shelter days above 30 as a proxy label. Leave-one-shelter-out AUC was 0.4491 to 0.4683.
- A Dryad kennel-behaviour file request returned HTTP 401/403, so no records from it entered training.
- The document states that shelter intake and online publication start different clocks, and that the experiment cannot rule out other transfer methods.

### Inferences
- The within-Sonoma scores suggest a signal existed there but did not carry over. This is not a like-for-like comparison, because the document does not say the within-Sonoma models used the same reduced fields as the transfer model.
- Adding more US shelter tables with the same shared fields is unlikely to change the result much. This is a judgement, not a tested result.
- Sonoma lists no licence, so that trained model's commercial-use status is unresolved and it should stay out of any submitted system.

### Gaps
- No transfer test on Austin, Long Beach or San Jose with breed, sex and size mappings is recorded in this document.
