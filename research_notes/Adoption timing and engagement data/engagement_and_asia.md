# Pet-listing engagement data and Asian adoption data (checked 31 December 2026)

This note adds only what is new since the 30 December notes in `research_notes/Pet adoption datasets and evidence/`.

**Bottom line.** No source was found that passes the commercial-use test and gives per-listing engagement together with adoption timing. One public repository (Ly and Protopopova, Adopt-a-Pet "Rehome") appears to hold exactly these fields, which corrects the earlier finding that no open copy existed. It has no licence, so it should not be used. No new Malaysian or Southeast Asian row-level adoption data was found.

Evidence tags: **[read]** page or document text read directly; **[extract]** page read through a fetch tool that returns a summary, so wording may not be verbatim; **[snippet]** search-result summary only, unverified. No request was sent to petfinder.my. No dataset file was downloaded, no account was created, no form was submitted and nobody was contacted. One R analysis script (code, not data) and two publication or agreement PDFs were read.

## 1. Public datasets or research releases with engagement per listing

### Takeaway
The Ly and Protopopova GitHub repository is a public release that, judging from its analysis script, contains listing creation and adoption dates, profile views, application counts, question counts and the listing story for Adopt-a-Pet Rehome listings. It states no licence, so it fails the competition's commercial-use condition.

### Cited Findings
**Ly and Protopopova, Rehome repository (new)**
- The paper states: "The full data and R script used for analysis can be found at https://github.com/lexisly/rehome_diversion." The data cover Rehome listings from 1 January 2017 to 21 May 2021. The article is CC BY 4.0. [extract] [Ly and Protopopova, Animal Welfare 2023, PMC10936303](https://pmc.ncbi.nlm.nih.gov/articles/PMC10936303/)
- The repository lists `Ly_Protopopova_Rehome_Cats.xlsx`, `Ly_Protopopova_Rehome_Dogs.xlsx`, an R script and a README. No licence statement appears. [extract] [repository](https://github.com/lexisly/rehome_diversion)
- GitHub's repository record shows `license: null`; created 15 August 2022. [extract] [GitHub API](https://api.github.com/repos/lexisly/rehome_diversion)
- The R script references `created.at`, `adopted.at`, `updated.at`, `profile.views`, `number.of.applications`, `number.of.answers.to.profile`, `number.of.questions.to.profile`, `photo.count`, `story`, `status`, `relinquisher.id`, `pet.name`, `state`, `city`, `postal.code`, breed, colour, age, gender, size, sterilisation and compatibility fields. It derives days between creation and adoption. [extract] [R script](https://raw.githubusercontent.com/lexisly/rehome_diversion/main/Ly_Protopopova_Rehome_Code.R)
- The sample reported for the paper is 148,826 listings (100,342 dogs, 48,484 cats). [snippet] [Cambridge article](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/E44CDEC23909FCA502E91D9F4CC2508D/S0962728623000088a.pdf/predictors-of-successful-diversion-of-cats-and-dogs-away-from-animal-shelter-intake-analysis-of-data-from-a-self-rehoming-website.pdf)
- The repository README states no reuse or permission terms. The end of the article page shows no data availability or data licence statement. [extract] [README](https://raw.githubusercontent.com/lexisly/rehome_diversion/main/README.md)
- **Verdict: not usable.** Failing condition: no licence stated for the data. The article's CC BY 4.0 licence does not license the repository files. What would change the verdict is a commercial-use licence from someone with authority over the data (the authors and, probably, Adopt-a-Pet). Whether to seek one is a decision for the user; nothing was sent.

**Cornelison et al. 2025 (Rehome)**
- 202,163 profiles (2 January 2017 to 26 June 2021) with number of profile views and outcome; 102,151 after filtering. Length of stay runs from profile creation to the update to an adoption outcome. The authors thank Adopt-a-Pet, "who gave us access to their data". The article is CC BY 4.0 and mentions supplementary material; no data deposit statement was found in a keyword search of the PDF text. [read] [article](https://jsmcah.org/index.php/jasv/article/download/69/308)
- **Verdict: not usable** (data not released).

**Lamb et al. 2021 (click experiment)**
- A 2024 correction replaces the S2 (R code) and S3 (CSV, 247 KB) supporting files, which had been uploaded incorrectly. The article is under a Creative Commons Attribution licence; the correction page states no separate licence for the files. [extract] [correction, PMC11620425](https://pmc.ncbi.nlm.nih.gov/articles/PMC11620425/)
- The study is an online experiment in which participants clicked, or did not click, a link to a dog's profile. Background had no detectable effect. [snippet] [paper](https://doi.org/10.1371/journal.pone.0255551)
- **Verdict: not useful for this objective.** It has clicks from recruited participants, with no adoption outcome or time to adoption. Licence of the CSV is unclear to the extent that only the article licence was seen.

**Petfinder.com profile corpus (Markowitz)**
- A later Meaning Extraction Method paper reuses a corpus of 115,318 unadopted and 560,686 adopted Petfinder.com profiles and shares outputs at osf.io/trf5z. [snippet] [Frontiers article](https://www.frontiersin.org/journals/communication/articles/10.3389/fcomm.2021.588823/full)
- The OSF project is public and records no licence (`node_license: null`). Its files were not inspected. [extract] [OSF API](https://api.osf.io/v2/nodes/trf5z/?embed=license)
- **Verdict: not usable** (no licence). A search summary also said the corpus has no time-listed field. [snippet]

**TruthfulPaws (aggregated listing durations)**
- Reports about 6 million listings, 2020 to April 2026. Its source is daily scraping of Petfinder public listings plus Shelter Animals Count state aggregates. Days listed is the gap between first and last observation, and disappearance after at least 7 days is counted as adoption. No public raw-data download and no licence are stated; aggregated cuts are offered on request "for academic use". [extract] [methodology](https://truthfulpaws.com/adoption-data/methodology)
- **Verdict: not usable** (scraped source, no licence, academic-use offer only, adoption is a proxy).

**Repository searches**
- A web search naming Zenodo, Figshare and Mendeley surfaced no dataset combining views, inquiries and days to adoption. [snippet]
- Petfinder's shelter dashboard reports total views and inquiries per pet to the listing organisation. It is not a public dataset. [snippet] [Petfinder help](https://help.petfinder.com/hc/en-us/articles/360056924654-Statistics-Using-Statistics-and-Reports)

### Inferences
- The earlier statements "Rehome holds profile views but is not public" and "No openly downloadable dataset with views, inquiries or saves tied to adoption timing was found" are now out of date as a matter of availability, though not of permitted use.
- The repository appears to include pet names, owner identifiers, city, postal code and free-text stories. Treat it as potentially containing personal information. Nothing found shows that Adopt-a-Pet authorised reuse beyond the paper.
- Only the paper's authors and Adopt-a-Pet could grant a commercial-use licence. That would be a partnership request, not a download.
- Views and applications in such data would be lifetime totals, which accumulate with time listed. Using them to predict waiting time would leak the target.

### Gaps
- The spreadsheets were not opened. Column presence, completeness and row counts are inferred from the script and paper.
- The Cornelison supplement was not opened.
- OSF, Dryad and Harvard Dataverse were not searched through their own search interfaces.
- No osf.io deposit for the original 2019/2020 Markowitz paper was found.

## 2. Official APIs and their terms

### Takeaway
Petfinder.com's API has been decommissioned. RescueGroups is the one live API found that documents adopted status and adoption dates, but its terms give only temporary use and display, so it is not a clean route to a training set or a redistributable model input; it also documents no engagement fields.

### Cited Findings
**Petfinder.com**
- The Petfinder API was announced as decommissioned after 2 December 2025, with a Custom Pet List Widget as the replacement. [snippet] [Petfinder help](https://help.petfinder.com/s/article/Petfinder-Site-Upgrade-and-Maintenance-December-2025); corroborated by a third-party post [snippet] [Airdrie Media](https://www.airdriemedia.com/petfinder-shuts-down-its-api/)
- The legacy and GraphQL API terms are reported to bar commercial use of the feed. [snippet] [API terms](https://www.petfinder.com/api-terms-of-service/), [GraphQL terms](https://www.petfinder.com/public-graphql-api-terms-of-service/). Both pages returned HTTP 403 to the fetch tool, so no wording is quoted.
- **Verdict: not usable** (no open API; commercial use reported as barred).

**RescueGroups.org** [read] [API Terms of Service](https://rescuegroups.org/api-terms-of-service/)
- "These Terms do not grant you any rights to the data accessed through the API other than for temporary use and display in your services. The data may be temporarily cached in your system for use in your applications."
- "You may not share data with other parties or use the data with any website or service other than what is specifically described in your API Key without the express permission of RescueGroups.org."
- "If your service uses API data with any artificial intelligence (AI) tool, any machine learning (ML) tool, or any large language model (LLM), you must disclose this in your API key details. This includes using API data to train, fine-tune, or evaluate a model, or sending API data to an AI model or third-party AI service for processing."
- "Each organization may choose not to share its data with services that use AI. You may not use an organization's API data with AI tools if that organization has opted out."
- "All copies of the data, including backups, and all information derived or extracted from the data must be immediately removed if your access to the API is terminated."
- For educational projects: "All data and copies of the data should be deleted when the project is complete."
- The terms require the owning organisation's name to be shown with each animal or its data, but require no RescueGroups.org attribution or logo. The full terms text contains no tracker-image rule, although a search summary claimed one. [read]
- The licence to access the API is "limited, non-exclusive, non-transferable and revocable", for developing, testing and supporting "your websites, services, products, and applications". [read]
- "You may charge a fee for your services, however you may not sell, rent, or lease access to the API or the API data." [extract] [API Terms of Service](https://rescuegroups.org/api-terms-of-service/)

**RescueGroups data model** [extract] [API v5 docs](https://api.rescuegroups.org/v5/public/docs)
- Views include `available` and `adopted`; date fields include `createdDate`, `availableDate`, `adoptedDate` and `updatedDate`. The list endpoint is described as returning animals of every status, including adopted. No view, favourite or inquiry fields appear in the documentation.
- RescueGroups separately runs a Pet Adoption Tracker that counts listing views for member organisations. [snippet] [tracker](https://rescuegroups.org/services/pet-adoption-tracker/)
- **Verdict: not usable without written permission.** ML use is contemplated if disclosed and organisations have not opted out. However, data rights are limited to "temporary use and display", and on termination all copies and "all information derived or extracted from the data" must be removed, which conflicts with handing over retrainable weights. The data is not licensed CC0, CC BY or similar. A key would also be needed (not requested). No engagement fields are documented.

**Adopt-a-Pet**
- The API "can only be used pursuant to the contractual details of the partnership"; partners need a signed agreement that sets "the length, fees and terms of use". No view fields, caching clause or ML clause appear in the retrieved metadata. [extract] [partner API docs](https://partner-apis.adoptapet.com/view/metadata/RznHHwtr)
- **Verdict: not usable without a signed agreement.**

**PetRescue (Australia)**
- PetRescue publishes REST documentation for listing search and single-listing endpoints. [snippet] [API docs](https://www.petrescue.com.au/api/docs/listings_search). The pages returned no readable content to the fetch tool, so access conditions and fields are unknown.
- PetRescue's pages state that information posted to the site, including photos and animal descriptions, "becomes the property of PetRescue". [snippet] [code of ethics](https://www.petrescue.com.au/code-of-ethics)
- **Verdict: unclear** (no licence or API terms retrieved; no grant of commercial use seen).

### Inferences
- None of the APIs offers a licence of the kind the organiser FAQ names (CC0, CC BY, MIT, Apache 2.0).
- A RescueGroups pull would also struggle with the winner requirement that the organiser can retrain the model, because the training data could not be handed over and must be deleted if access ends.

### Gaps
- Petfinder.com, PetRescue terms of use and Adopt-a-Pet terms of use texts were not read.
- Whether a public RescueGroups key in fact returns adopted animals, and how far back, was not tested.

## 3. Malaysian, Southeast Asian and wider Asian open data

### Takeaway
No new Malaysian or Southeast Asian listing-level or intake-to-adoption dataset was found. The data.gov.my catalogue, not queried directly before, showed nothing on animals, shelters or adoption.

### Cited Findings
**Malaysia**
- The data.gov.my catalogue page listed no dataset on animals, strays, shelters, adoption or veterinary services; the nearest entries were fisheries series. [extract] [data catalogue](https://data.gov.my/data-catalogue)
- A Malay-language search found no stray-adoption dataset. Majlis Perbandaran Hulu Selangor lists a report on stray animals caught, which is enforcement data, not adoption data. [snippet] [MPHS data terbuka](https://mphs.gov.my/ms/mphs/sumber/data-terbuka)

**Indonesia and Thailand**
- A search with Indonesian and Thai terms found no shelter adoption records. Mars's State of Pet Homelessness project gives country-level estimates, including 14.7K shelter cats and dogs for Indonesia and 28.6K for Thailand. These are aggregates. [snippet] [Indonesia report](https://cms.stateofpethomelessness.com/s3media/2024-01/soph-indonesia.pdf?VersionId=hbVZrxNY31mVrB_wYqJ.pQxOPSgPKUoQ), [Thailand report](https://cms.stateofpethomelessness.com/s3media/2024-01/SoPH-Thailand.pdf?VersionId=R0gHLIOsVdrF1kjc2hbf18jxPLs8EBW2)

**Pet data directory**
- The first 100,000 characters of the PawsitivID dataset directory showed no Malaysian, Singaporean or Vietnamese entry and no views, clicks or applications data; its Southeast Asian entry is the Mars population-estimate project (Indonesia, Philippines, Thailand). [extract] [directory](https://www.pawsitivid.com/open-pet-data/sources)

**Singapore**
- A search surfaced no animal adoption dataset on data.gov.sg. [snippet]

**South Korea (East Asia, not previously checked)**
- The rescued-animal lookup API of the Animal and Plant Quarantine Agency (data.go.kr 15098931) is free and labelled "이용허락범위 제한 없음" (no restriction on scope of use). Filters cover rescue date, modification date, species, region, shelter and a state of all, `notice` or `protect`. [extract] [API page](https://www.data.go.kr/data/15098931/openapi.do)
- The retrieved page lists no response fields and no adopted or closed state value. [extract] [same page](https://www.data.go.kr/data/15098931/openapi.do?format=md)
- **Verdict: unclear.** The licence label permits use, but a time-to-adoption label is not confirmed, and no engagement fields are documented. A service key requires registration, which was not done.

**Seoul (East Asia, discontinued)**
- Dataset OA-21088, animals awaiting adoption at the Seoul Animal Welfare Support Centre, has adoption status codes N (waiting), P (in progress) and C (completed), plus sex, age, weight and appearance. Its licence is KOGL Type 1 (attribution; commercial use and modification allowed). No listing date or adoption date field was reported. The page says the service ends following a database change and transfer; it shows both 28 May 2025 and 30 December 2026 as end dates. [extract] [Seoul open data](https://data.seoul.go.kr/dataList/OA-21088/S/1/datasetView.do)
- **Verdict: not usable for timing** (discontinued, no dates reported). The successor or companion dataset OA-21089 was not opened.

**Korean service-animal file (not relevant)**
- data.go.kr 15176860 lists former service animals for adoption, with breed, sex, neutering, story and an adoption status column, under no usage restriction. It has no adoption date column and covers retired working animals only. [extract] [file page](https://www.data.go.kr/data/15176860/fileData.do)
- **Verdict: not usable** (no duration, unrepresentative population).

**Taiwan (re-check)**
- Dataset 85903 is under Open Government Data License v1.0 and has `animal_opendate`, `animal_closeddate` and animal status fields. The page does not say whether closed or adopted animals are included. [extract] [data.gov.tw](https://data.gov.tw/en/datasets/85903)
- **Verdict: unchanged.** Metadata usable; no ready adoption label.

### Inferences
- The Korean API is the one new Asian lead worth a documentation check: if its response includes a process state such as ended-by-adoption with notice dates, it would give East Asian intake-to-adoption durations under an unrestricted label. This is a hypothesis, not a finding. It would still be shelter intake data, not listing engagement data.
- Foreign shelter durations have already transferred poorly to Malaysian listings in this project (see the earlier report), so expected value is low.

### Gaps
- The Korean API's response schema and guide document were not retrieved; the catalogue `openapi.json` holds only dataset metadata. It is therefore unknown whether there is both an adoption end state and an end date.
- About two thirds of the PawsitivID directory page was not read.
- The data.gov.my result came from one catalogue page read through a summariser; a keyword query of the catalogue API was not run.
- data.gov.sg and data.gov.hk catalogues were not queried directly; Hong Kong returned nothing in search. Vietnamese, Philippine and Japanese sources were not searched.

## 4. Research partnerships and data-request programmes

### Takeaway
No programme with a stated turnaround time was found. The routes that exist either forbid commercial use (Shelter Animals Count) or need a private agreement that would not give data equally available to all entrants.

### Cited Findings
**Shelter Animals Count**
- A free download of a sample of 2021-2023 intake and outcome data from over 1,200 US organisations is offered through a web form. No turnaround time is stated; the page redirects to a download after the form. [extract] [data request](https://www.shelteranimalscount.org/data-request/)
- The requestor Data Use Agreement grants a "non-exclusive, revocable, limited, non-transferable license" for "(1) research, reporting, scholarly, or academic purposes, or (2) Recipient's internal, non-commercial use", forbids commercial use without prior written consent, and allows publication of aggregated or summarised data only. [read] [agreement](https://www.shelteranimalscount.org/wp-content/uploads/2023/02/SAC-Requestor-Data-Use-Agreement.pdf)
- **Verdict: not usable** (non-commercial).

**PetRescue**
- Research data are described as available on request from PetRescue as owner and guardian of the data, for researchers who meet its criteria for confidential data. No turnaround is stated. [snippet] [Nakamura 2020](https://doi.org/10.3390/ani10010152), [advocacy and research page](https://www.petrescue.com.au/advocacy-and-research)
- **Verdict: not usable as things stand** (by request and confidential; fails "publicly available and equally accessible" unless the Reasonableness Standard is met).

**Adopt-a-Pet**
- Access for researchers has been granted case by case (Cornelison et al.). No published programme or turnaround was found. [read] [article](https://jsmcah.org/index.php/jasv/article/download/69/308)
- **Verdict: not usable without a written commercial-use grant.**

**Competition constraints on any partnership**
- External data must be publicly available and equally accessible at no cost, or meet the Reasonableness Standard, and the organiser FAQ requires a licence that allows commercial use. The host does "not recommend the contacting of actual Malaysian shelters and rescuers". These are recorded in the earlier rules note. [project note](file:///D:/petfinder-ai-fur-good/research_notes/Pet%20adoption%20datasets%20and%20evidence/rules_and_malaysia.md), [Rules](https://www.kaggle.com/competitions/petfinder-ai-fur-good/rules), [discussion 772118](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/772118)
- `docs/REAL_ENGAGEMENT_SEARCH.md` proposes a direct export from PetFinder.my or a Malaysian shelter. That step conflicts with the host's later advice as far as shelters are concerned. [project note](file:///D:/petfinder-ai-fur-good/docs/REAL_ENGAGEMENT_SEARCH.md)

### Inferences
- With final submission on 28 February 2027 and no stated turnaround anywhere, a partnership is unlikely to deliver licensed data in time. This is a judgement, not a sourced estimate.
- The practical route to engagement data is to have the product log it going forward from consenting testers in the entrant's own community, which the host suggested for testing.

### Gaps
- No Adopt-a-Pet, Petfinder.com or ASPCA research request programme page was located.
- Turnaround times are not stated by any source read.
