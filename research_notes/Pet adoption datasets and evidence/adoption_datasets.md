# Pet adoption outcome and length-of-stay datasets

Compiled 30 December 2026. No request was made to petfinder.my or its apps or endpoints. No account was registered, no form or email was sent, and no full dataset was downloaded (only description pages, metadata APIs, one three-record sample of the Taiwan feed, and one open-access journal PDF).

Verification tags used below:

- **[publisher]**: read on the publisher's own page or metadata API.
- **[card]**: read on a Kaggle or Hugging Face dataset card or listing API (the uploader's own claims).
- **[paper]**: read in the paper text.
- **[snippet]**: seen only in a search-result summary; not confirmed.
- **[project note]**: recorded in an earlier document in this repository; not re-checked in this pass.

Column summaries, row counts and licences were extracted from pages by an automated fetch tool. Re-check any figure against the source before relying on it for a submission.

## Which datasets have real dates and time-to-adoption?

### Takeaway
Several US city shelter portals publish real per-animal intake and outcome dates, with tens of thousands to hundreds of thousands of rows, but they measure shelter intake to outcome, not listing publication to adoption. None of the municipal tables whose columns were seen has a description, photos, rescuer ID, fee or view counts; the profile-level data that does (PetRescue, Rehome) is not openly downloadable as far as this search found.

### Cited Findings

#### Catalogue: government and shelter records

| Dataset | Publisher and trust | Rows / years | Date and ID columns | Text / photo / views | Licence and competition use | Verification |
|---|---|---|---|---|---|---|
| Austin outcomes, legacy (9t4d-g238) | City of Austin; official | 173,775; 1 Oct 2013 to 5 May 2025 | Outcome DateTime and Outcome Type, Animal ID, DOB. No intake date; join to intakes (wter-evkm) | None | Public Domain; usable | [publisher] |
| Austin intakes, legacy (wter-evkm) | City of Austin; official | Same period | Intake DateTime, Intake Type, Intake Condition, Animal ID, Breed, Color, Age | None | Public Domain; usable | [publisher] |
| Austin current outcomes (gsvs-ypi7) and intakes (pyqf-r2dc) | City of Austin; official | Intakes from 5 May 2025 [snippet]; outcomes start date not confirmed; rows not checked | Outcomes has Intake Date, Outcome Date, Days in Shelter, Outcome Status | None | Licence not listed; unclear | [publisher] |
| Long Beach intakes and outcomes | City of Long Beach Animal Care Services; official | 58,716; modified 30 Dec 2026; start year not checked | intake_date, outcome_date, outcome_type, animal_id, intake_duration | No description or photo field in the 29 fields | CC BY 4.0; usable with attribution | [publisher] |
| Sonoma County intake and outcome (924a-vesw) | County of Sonoma; official | 35,008; updated 30 Dec 2026; years not checked | Intake Date, Outcome Date, Days in Shelter, Impound Number, Animal ID, Size, DOB | No description or photo field | Licence not stated; unclear | [publisher] |
| San Jose intake and outcome | City of San Jose; official | Six fiscal-year CSVs; rows not checked | Column list not seen | Not seen | CC0; usable | [publisher] |
| Dallas shelter data FY2022-23 (f77p-sgrc) | Dallas Animal Services; official | 34,831 | Intake Date and Time, Outcome Date and Type, Animal Id | No description or photo field | Licence not stated; unclear. Publisher does not guarantee accuracy | [publisher] |
| Louisville animal service intake and outcome | Louisville Metro; official | Rows not stated | intake date, outcome date and type, animal id, pet size, breed, color | No description or photo field | Custom "Open Data Platform Terms and Use"; read before use | [publisher] |
| Norfolk NACC (vfm4-5wv6) | City shelter; official | Not checked | Intake Date, Outcome Date, Outcome Type, Animal ID | None seen | Licence not listed; unclear | [publisher], via Socrata catalogue |
| Montgomery County Adoptable Pets (e54u-qx42) | Montgomery County MD; official | Current listings | In Date, URL Link, Pet Size; no outcome date | URL only | Public Domain | [publisher], via Socrata catalogue |
| LA County PawStats | LA County; official | 275,794 | Intake date, outcome date, animal type | Unknown | Not checked | [snippet] |
| Riverside County impound report | Riverside County; official | 2024 | Intake and outcome dates | Unknown | Not checked | [snippet] |
| Los Angeles intake data | City of LA; official | 2011 to 2013 | Intake only, per summary | Unknown | Not checked | [snippet] |
| Taiwan animal adoption (dataset 85903) | Ministry of Agriculture, Taiwan; official | Updated daily; count not stated | animal_opendate, animal_closeddate, animal_createtime, shelter ID, animal_id | album_file (photo URL), animal_remark, animal_caption; no views | Open Government Data License v1.0 | [publisher] |

Sources: [Austin legacy outcomes metadata](https://data.austintexas.gov/api/views/9t4d-g238.json); [Austin catalogue API](https://data.austintexas.gov/api/catalog/v1?q=animal+center&only=datasets) (also lists Norfolk and Montgomery); [Long Beach](https://data.longbeach.gov/api/explore/v2.1/catalog/datasets/animal-shelter-intakes-and-outcomes); [Sonoma](https://data.sonomacounty.ca.gov/api/views/924a-vesw.json); [San Jose](https://data.sanjoseca.gov/api/3/action/package_show?id=animal-shelter-intake-and-outcomes); [Dallas](https://www.dallasopendata.com/api/views/f77p-sgrc.json); [Louisville](https://data.louisvilleky.gov/api/search/v1/collections/dataset/items?q=animal%20service%20intake%20outcome); [LA County PawStats](https://data.lacounty.gov/datasets/animal-care-pawstats-data); [Riverside](https://data.countyofriverside.us/Health-and-Social-Services/Animal-Services-Animal-Impound-Report/9k7b-e6f8); [LA City](https://data.lacity.org/Sanitation/Animal-Services-Intake-Data/8cmr-fbcu); [Taiwan](https://data.gov.tw/en/datasets/85903).

Date inconsistencies seen on publisher pages:

- San Jose's description says data runs from 1 July 2018, but the listed files start at FY21-22. — [San Jose](https://data.sanjoseca.gov/api/3/action/package_show?id=animal-shelter-intake-and-outcomes)
- The Dallas "FY2022-2023" dataset says its data begins 1 October 2021. — [Dallas](https://www.dallasopendata.com/api/views/f77p-sgrc.json)

#### Catalogue: academic and platform research data

| Dataset | Publisher and trust | Rows / years | Contents | Access and licence | Verification |
|---|---|---|---|---|---|
| Protopopova et al., in-kennel behaviour predicts length of stay | Academic; peer reviewed (PLOS ONE) | 289 shelter dogs; published 2015 | Spreadsheet (384 KB) plus Stata code; behaviour and length of stay | CC0 on Zenodo; usable. Column list not seen. [project note]: Dryad file requests returned HTTP 401/403 to scripts | [publisher] |
| PetRescue dog profile photo study (Animals 2020, PMC7022657) | Platform data, academic analysis | Listings 2004 to March 2013; 122,634 dogs narrowed to 70,733 with length of stay; 8,332 photos scored | Date added and date removed after adoption (both entered by welfare groups), photo scores; median length of stay 17.89 days | Not public; available on request from PetRescue | [paper] |
| Rehome (Adopt-a-Pet) owner-to-owner listings, used by Cornelison et al. 2025 | Platform data, academic analysis | 202,163 profiles, 2 Jan 2017 to 26 Jun 2021; 102,151 after filtering | Species, age, size, temperament, profile views, outcome, profile creation and update dates | The article is CC BY 4.0; the data was provided to the authors by Adopt-a-Pet and no public deposit is stated in the main text | [paper] |
| PetRescue profile text study ([DOI 10.3390/ani9070464](https://doi.org/10.3390/ani9070464)) | Platform data, academic analysis | About 70,700 dog profiles | Profile description text linked to length of stay; the only lead found pairing listing text with waiting time outside PetFinder.my | No public deposit identified | [snippet] |

Sources: [Zenodo record](https://zenodo.org/records/5013284); [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.5n7p9) (page names no specific licence); [PetRescue study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7022657/); [Cornelison et al. 2025](https://jsmcah.org/index.php/jasv/article/download/69/308).

- The PetRescue paper gives 8,332 photos in the abstract and results but 8,322 in the methods. — [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7022657/)
- The Rehome paper notes that owners may fail to update listings, that about 43% of outcomes were excluded as ambiguous, and that listing volume was heavily skewed to 2020 (73,382 listings against 5,826 in 2017). Its median length of stay was 21 to 23 days for cats and 15 to 21 days for dogs on Rehome. — [paper](https://jsmcah.org/index.php/jasv/article/download/69/308)
- PetRescue publishes aggregate "State of Pet Adoption" reports with median days to adoption (for example about 14 days for cats and 21 for dogs in 2022-23). These are summaries, not row-level data. — [PetRescue 2022-23 report](https://www.petrescue.com.au/library/articles/the-state-of-pet-adoption-report-2022-2023) [snippet]
- A study of 184,805 Petfinder.com profiles on time online was mentioned in search results; no public deposit was identified. [snippet] — [Shelter Insights summary](https://shelterinsights.org/adopted-faster/)

#### Catalogue: Kaggle and Hugging Face

| Dataset | Trust | Rows / contents | Dates / text / photos | Licence and use | Verification |
|---|---|---|---|---|---|
| [PetFinder.my Adoption Prediction (2019)](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data) | Official platform competition release; Malaysia | 14,993 train and 3,972 test profiles; AdoptionSpeed 0 to 4 | No raw dates; description, photos, RescuerID, state, fee | Governed by that competition's rules (not read). See compatibility section | [project note] |
| [haileycheng/us-animal-shelter-intakes-and-outcomes](https://www.kaggle.com/datasets/haileycheng/us-animal-shelter-intakes-and-outcomes) | Named uploader; compiled from four official portals (Austin, Montgomery, Long Beach, San Jose); build script included | 359,420 stays, 329,828 animals; snapshot 24 Dec 2026; about 30 columns | Intake and outcome dates, days_in_shelter; no description or photos; person IDs removed; some source date errors left in | CC BY 4.0. The card says other sources are public domain or CC0, which this pass did not confirm for Austin's current tables | [card] |
| [mexwell/sonoma-country-animal-shelter](https://www.kaggle.com/datasets/mexwell/sonoma-country-animal-shelter) | Re-upload of county data | 26,187 rows; 26,183 matched county impound IDs | Shelter dates | Use the county source instead | [project note] |
| [whenamancodes/dog-adoption](https://www.kaggle.com/datasets/whenamancodes/dog-adoption) | Re-upload of The Pudding's one-day Petfinder.com (US, not .my) snapshot, 2019 | Over 3,000 adoptable US dogs | Descriptions; no adoption outcome or length of stay | Listed as "Other", with no terms in the description; unclear | [card] |
| [thedevastator/adoptable-dogs-in-the-us](https://www.kaggle.com/datasets/thedevastator/adoptable-dogs-in-the-us) | Probable duplicate of the above (identical byte size; inference) | Same | Same | "Other"; unclear | [card] |
| [rabieelkharoua/predict-pet-adoption-status-dataset](https://www.kaggle.com/datasets/rabieelkharoua/predict-pet-adoption-status-dataset) | **SYNTHETIC** (stated on the card), although published papers use it | PetID, PetType, Breed, AgeMonths, Color, Size, WeightKg, Vaccinated, HealthCondition, TimeInShelterDays, AdoptionFee, PreviousOwner, AdoptionLikelihood | No real dates | CC BY 4.0, but not evidence about real animals | [card] |
| [pushyanthmukkala/pet-shelter-dataset](https://www.kaggle.com/datasets/pushyanthmukkala/pet-shelter-dataset) | **SYNTHETIC** (subtitle) | About 74 KB | Not checked | CC BY 4.0 | [card] |
| [HackerEarth "Adopt a Buddy"](https://www.kaggle.com/datasets/mannsingh/hackerearth-ml-challenge-pet-adoption) | Anonymous re-upload of a hackathon; provenance unknown | About 18,834 train and 8,072 test | issue_date and listing_date; neither is an adoption date | Unknown; do not use | [card] listing, [snippet] columns |
| [katienguyen21/animal-shelter-forecasting](https://www.kaggle.com/datasets/katienguyen21/animal-shelter-forecasting-intakes-and-outcomes) | Uploader compilation; source not checked | About 14.6 MB | Not checked | LGPL 3.0 | [card] listing |
| [cfzhang2026/kawanfur-edge-artifacts](https://www.kaggle.com/datasets/cfzhang2026/kawanfur-edge-artifacts) | Another hackathon participant's artifacts; data source not stated | Model weights, "300-pet Malaysian shelter Adoption Twin embeddings" | Unknown provenance | CC BY-SA 4.0 label; do not treat as real shelter data | [card] |
| [kaimiyazawa/kept-trait-labels](https://www.kaggle.com/datasets/kaimiyazawa/kept-trait-labels) | Pet-memory labels, AI-written per subtitle | Not an adoption dataset | No outcomes | CC BY 4.0 | [card] listing |

#### Other leads from earlier project notes (not re-checked)

- [ASU Dataverse dog foster data](https://dataverse.asu.edu/dataset.xhtml?persistentId=doi%3A10.48349%2FASU%2FDQLNHM): 1,978 dogs and 2,574 foster experiences. [project note: docs/EXTERNAL_TRANSFER_DEC29.md]
- [earino/factory-austin-animal-adoption-90d](https://huggingface.co/datasets/earino/factory-austin-animal-adoption-90d): derived from Austin outcomes; did not provide Malaysian linkage. [project note]
- [Mendeley 6j4vh45f2p](https://data.mendeley.com/datasets/6j4vh45f2p/1): measures behaviour after adoption, so not a time-to-adoption source. [project note: docs/REAL_ENGAGEMENT_SEARCH.md]

### Inferences
- Intake-to-outcome is not listing-to-adoption. Shelter records include stray holds, pre-availability veterinary time, and outcomes such as transfer, return to owner and euthanasia. Filter to adoptions, or model the other outcomes as competing risks and open cases as censored.
- The haileycheng bundle is the quickest way to get a large multi-shelter table, but rebuilding from the city portals gives cleaner provenance. It overlaps Austin, Long Beach and San Jose, so do not add those again.
- These tables suit duration priors, survival baselines and feature-effect sanity checks. They cannot extend the PetFinder.my training set row for row.
- The project has already tried this once: a Sonoma-trained model ranked Malaysian listings near chance (AUC 0.526), and a 10% blend did not improve the baseline (0.73091 against 0.73128). [project note: D:\petfinder-ai-fur-good\docs\EXTERNAL_TRANSFER_DEC29.md]

### Gaps
- Row counts and column lists for San Jose, Austin's current tables, Norfolk and Louisville were not retrieved.
- Start years for Long Beach and Sonoma were not checked.
- LA County, Riverside and LA City were seen only in search results.
- A Montgomery County table with outcomes was not located (only Adoptable Pets), although the haileycheng card says it built stays from that portal.
- No row-level UK or Australian government dataset was identified in one targeted search; RSPCA publishes nothing row-level that this search found. UCI and Figshare were not specifically searched.
- The supplementary material of the Rehome paper was not opened, so a data deposit there cannot be ruled out.
- The related paper by Ly and Protopopova on Rehome data ([DOI 10.1017/awf.2023.8](https://doi.org/10.1017/awf.2023.8), Animal Welfare 2023) could not be fetched (HTTP 500), so its data-availability statement is unknown.

## Is there any Malaysian or Southeast Asian source?

### Takeaway
The only real Malaysian row-level adoption data found is the PetFinder.my 2019 competition release and its copies. No Malaysian or Southeast Asian shelter or government open dataset was found; Taiwan's official feed is the closest regional match by schema, but it is East Asian and shows current animals, not finished adoptions.

### Cited Findings
- A search for SPCA, SAFM and Malaysian shelter records surfaced no public dataset beyond PetFinder.my derivatives. [snippet]
- A search for data.gov.my and Department of Veterinary Services data returned only news and academic sources, including stray-population estimates and local neutering figures. [snippet] — [PMC10373340](https://pmc.ncbi.nlm.nih.gov/articles/PMC10373340)
- A Kaggle search for "pet adoption malaysia" returned two datasets: the lookup tables `takaishikawa/tak-petfinder-externals` and the US compilation by haileycheng. [card] — [Kaggle listing API](https://www.kaggle.com/api/v1/datasets/list?search=pet+adoption+malaysia)
- The Malaysian lookup file has 15 state rows, 67 cat breed rows and 250 dog breed rows, with no listing ID or activity time and an unknown licence. [project note: docs/REAL_ENGAGEMENT_SEARCH.md] — [dataset](https://www.kaggle.com/datasets/takaishikawa/tak-petfinder-externals)
- For Singapore, a third-party scraper (Apify) advertises SPCA Singapore listings. This is scraped content with unverified reuse rights, not a published dataset. [snippet] — [Apify](https://apify.com/marielise.dev/shelter-pet-finder)
- Taiwan dataset 85903 has 28 fields, including shelter ID, kind, variety, sex, body size, colour, age group, sterilisation, vaccination, remarks, photo URL, open date and close date. [publisher] — [data.gov.tw](https://data.gov.tw/en/datasets/85903)
- A three-record sample fetched from the Taiwan API showed all rows with status `OPEN`, `animal_closeddate` of 2999-12-31 (a placeholder), and open dates in November and December 2026. Two of the three remarks say the animal may be returned to where it was found after treatment. [publisher] — [API](https://data.moa.gov.tw/Service/OpenData/TransService.aspx?UnitId=QcbUEzN6E6DL&IsTransData=1&$top=3)

### Inferences
- The Taiwan feed, as served, gives no time-to-adoption label. Deriving one would need repeated snapshots over weeks, and disappearance from the feed would not prove adoption. Not every row is an adoption candidate.
- Obtaining real Malaysian outcomes beyond 2019 would need a direct, permitted export from a shelter or from PetFinder.my. The competition notes warn against using exclusive shelter data without confirming eligibility with Kaggle. [project note: docs/KAGGLE_COMPLIANCE_DEC29.md]

### Gaps
- "None found" is not "none exists". The data.gov.my catalogue was not queried directly, and searches in Malay, Thai, Indonesian and Vietnamese were not run.
- Whether the Taiwan API can return closed or adopted records was not tested.
- Hong Kong, Singapore (data.gov.sg), Japan and Korea government portals were not searched directly.

## Which contain listing engagement (views, inquiries, saves)?

### Takeaway
No openly downloadable dataset with per-listing views, inquiries or saves tied to adoption timing was found. Rehome holds profile views but is not public.

### Cited Findings
- The Rehome data includes "number of profile views" for 202,163 profiles; access was granted to the authors by Adopt-a-Pet. [paper] — [Cornelison et al. 2025](https://jsmcah.org/index.php/jasv/article/download/69/308)
- A study of photo backgrounds and profile clicking behaviour is an experiment on clicks, not a length-of-stay dataset. [snippet] — [PMC8675723](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8675723/)
- A Facebook engagement study makes data available by author request and would need matching shelter records. [project note: docs/REAL_ENGAGEMENT_SEARCH.md] — [MDPI Animals 14(22):3217](https://www.mdpi.com/2076-2615/14/22/3217)
- The PetFinder.my Pawpularity competition has 9,912 photos with a traffic-derived popularity score, but it is not linked to adoption outcomes. [project note] — [Pawpularity data page](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data)
- An earlier project screen of 70 Kaggle and Hugging Face identifiers found no usable Malaysian event and outcome panel. [project note: docs/REAL_ENGAGEMENT_SEARCH.md]

### Inferences
- Lifetime view counts accumulate with time listed, so using final views to predict waiting time would leak the target. Any engagement feature needs a fixed early window.

### Gaps
- No source found contains saves or inquiry events alongside adoption dates.
- PetRescue's and Adopt-a-Pet's internal analytics may include engagement, but no public row-level release was found.

## Which are synthetic or re-uploads of the PetFinder.my competition data?

### Takeaway
Many Kaggle entries are copies or derivatives of the 2019 PetFinder.my data and add no new listings; at least two adoption datasets are openly synthetic.

### Cited Findings

Synthetic (stated by the uploader):

- [rabieelkharoua/predict-pet-adoption-status-dataset](https://www.kaggle.com/datasets/rabieelkharoua/predict-pet-adoption-status-dataset) [card]
- [pushyanthmukkala/pet-shelter-dataset](https://www.kaggle.com/datasets/pushyanthmukkala/pet-shelter-dataset) [card]
- [databasesample.com pet shelter intakes and adoptions](https://databasesample.com/datasets/pet-shelter-intakes-and-adoptions-dataset/t/adoptions), a sample database with 130 adoptions [snippet]

PetFinder.my re-uploads or derivatives (flagged; inferred from titles unless noted, files not opened). All from the [Kaggle listing API](https://www.kaggle.com/api/v1/datasets/list?search=petfinder+adoption&sortBy=votes) [card]:

- `datuman/petfinder-adoption-tabular-only-tables` (CC0 label). Confirmed by an earlier project check: 14,993 train rows, all 14,993 PetIDs already in the official table, zero new. [project note]
- `gl2024/petfinder-adoption-prediction` (MIT label)
- `vivekprasadkushwaha/petfinder-my-adoption-prediction-momc` (MIT label)
- `vineethakkinapalli/petfinder-competition-adoptionspeed` (licence unknown)
- `ivotimev/petfinder-adoption-prediction-segmented-1` (unknown)
- `thegt22/petfindermy-adoption-prediction-sorted-images` (unknown)
- `jgomezromero/petfinder-images` (unknown)
- TensorFlow's [`pet_finder`](https://www.tensorflow.org/datasets/catalog/pet_finder) catalogue entry and tutorial use the competition data in simplified form. [snippet]
- `multabench/core-img-cls-petfinder` on Hugging Face references the Kaggle data. [project note]

Possibly related, not checked: `ma7555/cat-breeds-dataset` (images "as labeled by advertisers for adoption"; original source not verified) and `drzraf/petfinder-dogs` on Hugging Face.

### Inferences
- A CC0 or MIT label placed on a copy by an uploader does not override the original competition's terms. Cite and download only from the official competition page.
- Merging any of these copies with the official data would duplicate rows and contaminate validation folds.

### Gaps
- File-level comparison was not done for any copy in this pass.

## How compatible is each with PetFinder.my listing fields, and may it be used in a public competition entry?

### Takeaway
Only the 2019 PetFinder.my release matches the listing schema. External shelter tables overlap on species, age, sex, breed, colour and sometimes size or sterilisation, and lack description, photos, fee, quantity, health detail and rescuer ID.

### Cited Findings

Field compatibility, based on the column lists seen on the pages cited above. "Map" means a manual code mapping is needed.

| PetFinder.my field | Austin | Long Beach | Sonoma | haileycheng bundle | Taiwan 85903 | Rehome (per paper) | PetRescue (per paper) |
|---|---|---|---|---|---|---|---|
| Type (dog/cat) | Yes | Yes | Yes | Yes | Yes | Yes | Yes (study uses dogs) |
| Age | DOB or age text | DOB | DOB | DOB, age at intake | Coarse group | Yes | Not listed |
| Breed | Map | Not in the 29 fields | Map | Map, mixed flag | Variety, map | Not listed | Yes |
| Colour | Map | Primary, secondary | Map | Map | Map | Not listed | Not listed |
| Gender | Yes | Yes | Yes | Yes | Yes | Not listed | Not listed |
| MaturitySize | No | No | Size | Not listed | Body type | Size | Not listed |
| Sterilised | In sex field (legacy) or flag (current) | Not listed | Not listed | altered | Yes | Not listed | Not listed |
| Vaccinated, Dewormed, Health | Intake condition only | Intake condition | Intake condition | Intake condition | Vaccination, remarks | Temperament; medical not confirmed | Not listed |
| Fee, Quantity, FurLength | No | No | No | No | No | Not listed | Not listed |
| Description | No | No | No | No | Short Chinese remarks | Not listed | Text analysed in a separate study [snippet] |
| Photos | No | No | No | No | Photo URL | Not listed | Scored photos |
| RescuerID | No | No | No | Shelter only | Shelter ID | Not listed | Welfare groups enter dates |
| State | No (non-Malaysian) | No | No | No | No | No | No |
| Target | Intake to outcome days | Same | Same | Same | None yet | Listing to outcome days | Listing to removal days |

Not in the table: Dallas, Louisville and Norfolk have type, breed and intake and outcome dates. Louisville also has colour, sex and pet size; Norfolk has colour, sex and age. None of the three shows a description, photo or fee field. San Jose's columns were not seen.

Competition-use rules:

- The project's verified dossier states that free, publicly available external datasets and documented synthetic transactions or profiles are allowed under Rule B.6 (Reasonableness Standard). [project note: D:\petfinder-ai-fur-good\KAGGLE_COMPETITION_VERIFIED_DUMP.md]
- A later compliance note says to confirm that external data is equally available free or meets the reasonableness, licensing and reproducibility conditions; not to use exclusive shelter data without resolving eligibility with Kaggle; and to keep synthetic training experiments out of official results unless cleared. It also records that rule B4 limits competition data to noncommercial permitted uses and that winners must license under open terms. [project note: D:\petfinder-ai-fur-good\docs\KAGGLE_COMPLIANCE_DEC29.md]
- The same materials prohibit scraping or copying live PetFinder.my listing data, on pain of disqualification. [project note: the dossier above] — [competition page](https://www.kaggle.com/competitions/petfinder-ai-fur-good)

### Inferences
- Lowest licence risk: Long Beach (CC BY 4.0), Austin legacy (Public Domain), San Jose (CC0), Protopopova on Zenodo (CC0), Taiwan (OGDL v1.0), with attribution where required. This is a reading of the labels, not legal advice or a rules ruling.
- Treat Sonoma, Dallas, Norfolk and Austin's current tables as unclear until their terms are confirmed.
- The 2019 PetFinder.my data comes from a different competition from the current one. Listing it as a starter dataset suggests it is intended for use, but its own rules still apply to redistribution. Do not commit its records to a public repository.
- Malaysian relevance, best to worst: PetFinder.my 2019; then nothing real from Malaysia; then listing-based foreign data (PetRescue, Rehome, neither public); then shelter intake tables.

### Gaps
- The text of the 2019 competition's rules was not retrieved (the page did not render), so redistribution and reuse rights for that data are unverified here.
- The current competition's rules were not re-read on Kaggle in this pass; the statements above come from repository notes dated December 2026.
- Whether Kaggle or the host would treat a by-request dataset as "publicly available" is not established.
