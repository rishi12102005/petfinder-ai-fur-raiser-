# Competition data and licence rules, and Malaysian animal rescue sources (checked 30 December 2026)

Tags used in the findings: **[official, live]** = read today from the official page or the Kaggle API; **[official, local copy]** = official text stored in the project; **[official page]** = an organisation's or government's own page or document fetched today; **[secondary]** = news, blog or vendor page fetched today; **[snippet]** = seen only as a search-result summary, not opened. Fetched pages other than the Kaggle API text and the two PDFs extracted locally (Act 200, Act 772) passed through an automatic page summariser, so their wording is not verbatim unless stated. No petfinder.my address was requested.

## 1. External data, pretrained models, open-source licence and deadlines

### Takeaway
External data and pretrained models are allowed if they are free and public (or meet the Reasonableness Standard), and the organiser FAQ of 24 December 2026 adds that every one must have a licence that permits commercial use. Non-commercial and "research/academic only" terms are banned. The final deadline is 28 February 2027, 23:59 UTC.

### Cited Findings
**Official Rules** [official, live: the Rules page retrieved by Kaggle API on 30 December matched the local copy exactly after removing markup, spacing and punctuation] ([Rules](https://www.kaggle.com/competitions/petfinder-ai-fur-good/rules))

- B.6.a: "Subject to Subsection (b) below, you may use data other than the Competition Data (“External Data”) to develop and test your Submissions, except that Participants are strictly prohibited from scraping, crawling, or sending automated requests to the live PetFinder.my website or its production endpoints (historical PetFinder.my datasets hosted on Kaggle are permitted). However, you will ensure the External Data is either publicly available and equally accessible to use by all Participants of the Competition for purposes of the competition at no cost to the other Participants, or satisfies the Reasonableness Standard as described in Subsection (b) below."
- B.6.b: "The use of External Data and models is acceptable unless specifically prohibited by the Competition Host." The rule gives this example: "purchasing a license to use a proprietary dataset that exceeds the cost of a prize in the competition may not be considered reasonable."
- B.5.a (winners): the Submission and source code, "including both the data science/machine learning code and the web or mobile application source code", are licensed "under an Open Source Initiative-approved license (such as Apache 2.0 or MIT for software code, and CC BY 4.0 for written documentation) that in no event limits commercial or nonprofit use". The same clause continues: "In the event that input data or pretrained models with an incompatible license are used to generate your winning solution, you do not need to grant an open source license in the preceding sentence for that data and/or model(s)."
- C.6.b applies the open-source licence to the Submission and its source code, with the same exemption for incompatible data and models. It is not worded as winners-only.
- B.5.b exempts commercially available software that the Sponsor can procure for no more than a prize amount. B.7.a.i requires "training code, inference code, and a description of the required computational environment".
- B.4.a: Competition Data may be used "for non-commercial purposes only, including participation in the Competition and on Kaggle.com forums, and for academic research and education." B.4.b bans redistributing it to non-participants.
- B.2: "Each team may submit one (1) submission only." B.1.a: maximum team size is five.

**Organiser FAQ**, [discussion 772118](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/772118), posted 24 December 2026, "with input from the Kaggle team" [official, live, via Kaggle API]

- Question: "Can I train on free public data under a non-commercial licence (e.g. CC BY-NC) or 'academic use only' terms?" Answer: "No. Winning systems are meant to be used for real fundraising by PetFinder.my, shelters and rescuers, and the winner licence must not limit commercial use. Any external data or pretrained model used to build or run your system must have a licence that allows commercial use, such as CC0, CC BY, MIT or Apache 2.0. Data or models under non-commercial terms (CC BY-NC and similar) or \"research/academic use only\" terms aren't allowed in your submission, even if they're free to download."
- Own trained models: winners must provide weights and documentation, and PetFinder.my must be able to run, maintain, fine-tune or retrain them "without relying on any private framework and without retraining a large base model from scratch."
- Starter data: "You may use the starter datasets' information and photos in your system and demo video, as long as you credit PetFinder.my as the source." Raw datasets must not be offered for download. Photo download or share features must be judge-only or use public-domain or synthetic photos.
- The next two exchanges appear in the same thread. The API output left author names blank, so host authorship of the replies is unconfirmed.
- On 29 December a participant asked whether a public static-site GitHub repository holding 12 credited starter photos and listing details was acceptable. The reply was "Yes, that is fine".
- On 28 December a participant asked about the KDD Cup 1998 donor dataset (listed by UCI as CC BY 4.0, with an older request to notify contacts). The reply: "Please clarify with the donor dataset owner on their terms."
- "We do not recommend the contacting of actual Malaysian shelters and rescuers, as they do not have the necessary manpower and resources to test so many submissions." Tests should be run "within your community or friends."
- Generative AI coding tools are allowed. Ages 13 to 17 may join with two parental consent forms.

**Data and Overview pages** [official, live, via Kaggle API]

- Data page: entrants may combine the starter datasets "with free, publicly available external datasets (such as veterinary datasets, nonprofit donor benchmarks, or ad-click and bot-traffic logs) or documented synthetic transaction logs". Synthetic member profiles and simulated payments are allowed. ([Data](https://www.kaggle.com/competitions/petfinder-ai-fur-good/data))
- Data page: "Do not scrape, crawl, or send automated requests to the live PetFinder.my website, app, or production endpoints, and do not copy live listing data into your system. Any submission that does so will be disqualified."
- Timeline: final submission 28 February 2027; winners expected 30 April 2027; "All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted." The full Timeline page read today lists only the start date (15 December 2026), final submission and winners announcement, with no separate entry or merger cutoff; the organisers reserve the right to change it. ([Overview](https://www.kaggle.com/competitions/petfinder-ai-fur-good/overview))
- Writeup: one per team, up to 1,500 words; unsubmitted drafts are not judged; attached private notebooks and datasets become public after the deadline. ([Overview](https://www.kaggle.com/competitions/petfinder-ai-fur-good/overview))

**Conflict: entry and merger cutoff.** Local notes record 21 February 2027 on the organiser's petfinder.my briefing page, while the Kaggle API reported a merger deadline of 28 February (local files `D:/petfinder-ai-fur-good/KAGGLE_COMPETITION_VERIFIED_DUMP.md` and `D:/petfinder-ai-fur-good/docs/RULES_VERIFIED.md`; the organiser page was not rechecked). Treating 21 February as a conservative internal target is the safe course.

### Inferences
- The older local summary "free, publicly available external datasets are allowed" is incomplete. The commercial-use condition from the FAQ must be applied on top of it.
- The B.5.a exemption for incompatible inputs only relieves a winner from relicensing them. The later FAQ says such inputs "aren't allowed in your submission", so the exemption should not be relied on.
- Each candidate dataset needs four checks: public and free (or reasonably priced), licence allows commercial use, no live PetFinder.my collection, and redistributable or documented for reproduction.
- B.4.a limits the Competition Data to non-commercial use while the system is meant for real fundraising. The host permits historical PetFinder.my datasets and demo use, but the text read does not say how this applies to commercial operation after the competition.
- "Licence allows commercial use" is not defined for pretrained weights (licence on the weights versus licence on their training images, for example ImageNet). The project's rules note (`D:/petfinder-ai-fur-good/docs/RULES_VERIFIED.md`) already records this as open, and the FAQ text read today does not answer it.

### Gaps
- No answer on whether the commercial-use rule reaches the training data behind pretrained weights.
- Newer forum threads could not be listed (the CLI topics command failed), so only thread 772118 was rechecked today.
- The licences of the two starter competitions' data were not separately checked.

## 2. Malaysian organisations, open data and published statistics on strays and adoption

### Takeaway
No open, downloadable Malaysian dataset of shelter intake or adoption outcomes was found. What exists is a national stray-dog enforcement count given in parliamentary replies, small SPCA Selangor totals in annual reviews and news, and one survey-based journal article with CC BY 4.0 licensing.

### Cited Findings
**Government figures**

- 2025, Minister of Housing and Local Government Nga Kor Ming, written parliamentary reply about 29 October 2026: 45,804 stray-dog complaints, 24,195 operations, 80,412 dogs caught, 22,228 handed to the Veterinary Services Department (DVS), reclaimed or adopted. [secondary] ([Media Selangor, 30 October 2026](https://mediaselangor.com/en/2026/10/403979))
- 2025, a later written reply of 30 November 2026 as reported: 45,804 complaints, 24,822 operations, 81,626 dogs caught, 22,336 handed to DVS, reclaimed or adopted. The two replies disagree on everything except complaints. [secondary] ([The Star, 1 December 2026](https://www.thestar.com.my/news/nation/2026/12/01/dog-microchipping-proposed-as-bite-cases-exceed-12000))
- Health Ministry dog-bite cases: 15,786 (2024), 17,343 (2025), 12,422 (January to August 2026). [secondary] ([The Star](https://www.thestar.com.my/news/nation/2026/12/01/dog-microchipping-proposed-as-bite-cases-exceed-12000))
- DVS datasets on the archived data.gov.my portal (26 tagged) cover livestock and related subjects, not strays. [snippet] ([archive.data.gov.my](https://archive.data.gov.my/data/en_US/dataset/?tags=dvs_moa))
- DBKL's data.gov.my publisher page lists 96 datasets; none seen concerned animal control. [snippet] ([data.gov.my](https://www.data.gov.my/data/en_US/organization/kuala-lumpur-city-hall))

**Shelters (possible partners; none contacted and none known to be willing)**

- SPCA Selangor, intake 191 (2024) and 189 (2025); animals finding homes 187 (2024) and 153 (2025), down 18.2%. Puppy adoptions fell 19.3% and kitten adoptions 25.9%. In a typical month under 5% of its dogs and over 40% of its cats are adopted. [secondary] ([Sinar Daily, 3 July 2026](https://www.sinardaily.my/article/737775/focus/sports/spca-selangor-launches-world-cup-campaign-to-boost-adoptions))
- SPCA Selangor 2019 annual review: dogs 255 taken in and 134 adopted; cats 267 taken in and 249 adopted, 46 more fostered; 2,409 subsidised neuterings. [snippet] ([AR2019](https://www.spca.org.my/wp-content/uploads/2021/04/AR2019_WebRes.pdf))
- SPCA Selangor 2018 annual review: dogs 476 taken in and 172 placed; cats 411 taken in and 340 placed. [snippet] ([AR2018](https://www.spca.org.my/wp-content/uploads/2020/09/AR2018_181218.pdf))
- PAWS Animal Welfare Society (Subang) is listed with over 250 dogs and 250 cats; other listings give about 400 or 500 animals. No annual intake or adoption totals were found. [snippet] ([Hati.my](http://www.hati.my/animal-welfare-2/paws/), [FMT 2021](https://www.freemalaysiatoday.com/category/top-lifestyle/2021/08/31/this-merdeka-day-donate-and-own-a-patch-of-paws))
- SSPCA (Sarawak) was reported planning a house-to-house census of pet dogs and cats for vaccination and neutering planning. [snippet] ([Cats FM](https://www.catsfm.my/trendings/bilik-berita-cats/3768))

**Research**

- A survey of 704 Klang Valley adults by authors at University of Malaya and Universiti Kebangsaan Malaysia; article licensed CC BY 4.0, data under CC0 unless otherwise credited, survey data in the manuscript and supplement. [secondary: journal article on PMC; final part of page not read] ([PMC10373340](https://pmc.ncbi.nlm.nih.gov/articles/PMC10373340/))
- That article repeats estimates of about 6 million stray dogs and 5 million stray cats in Malaysia and says true numbers are unknown; it also cites pet ownership in 2018 of 402,500 dogs and 795,000 cats, and reported abuse cases of 463 (2016), 510 (2017), 662 (2018). These are second-hand figures within the article. ([PMC10373340](https://pmc.ncbi.nlm.nih.gov/articles/PMC10373340/))
- UPM work found was on parasites, disease and campus trap-neuter-return, not shelter outcomes. An OpenAlex keyword search for Malaysian stray and shelter adoption returned zero works. [snippet] ([example: Tropical Biomedicine 2022](https://msptm.org/files/Vol39No1/tb-39-1-006-Nur-Amalina-N.pdf))

### Inferences
- About 27 to 28% of dogs caught in 2025 are accounted for as handed over, reclaimed or adopted (22,228/80,412 and 22,336/81,626). This does not show what happened to the rest, and it is not an adoption rate.
- Malaysian data is too sparse to train or validate an adoption model. It is usable as context and for impact framing, with the source and year shown beside each figure.
- The survey data is the clearest openly licensed Malaysian item found, but it measures public attitudes, not pet outcomes.
- Local notes list SPCA Selangor's general manager as a competition judge, and the FAQ discourages contacting shelters. Approaching SPCA Selangor before judging would be inappropriate.

### Gaps
- No SPCA Selangor annual review for 2020 to 2025 was found.
- No DBKL, MBPJ or Selangor council capture or adoption breakdown was found, and no dataset from DVS, KPKT or data.selangor.gov.my. Absence from search does not prove none exists.
- The parliamentary replies were read through news reports, not the Hansard.

## 3. Costs of pet food, vaccination, deworming and neutering in ringgit

### Takeaway
Neutering has usable dated sources (a charity tariff and clinic-published ranges). Food prices come from retailer and blog listings, and standalone private vaccination and deworming prices are weakly sourced.

### Cited Findings
**Veterinary**

- SPCA Selangor clinic (Ampang Jaya): spay or neuter cat RM120, dog RM180; vaccination RM50; deworming RM5; RM20 surcharge if in heat or pregnant. Page metadata dated 30 November 2022; prices may change. [official page] ([SPCA](https://www.spca.org.my/what-we-do/spay-neuter/))
- Clinic-published ranges checked 11 November 2026: male cat RM70 to RM145, female cat RM105 to RM195 (8 records each). The page says these are not a Malaysian average. [secondary] ([Klinik Haiwan](https://klinikhaiwan.com.my/en/prices/cat-dog-neutering/))
- Same page: subsidised dog neutering RM170 (MNAWF, up to 15 kg; normal RM250) and RM180 (SPCA); private female dog spay estimate RM400 to RM1,500 by weight (third-party estimate). [secondary] ([Klinik Haiwan](https://klinikhaiwan.com.my/en/prices/cat-dog-neutering/))
- One 2026 guide gives core vaccine boosters as RM40 to RM60 at government clinics and RM60 to RM120 privately. [snippet] ([Pet Care Malaysia](https://petcaremalaysia.com/vet-price-guide))

**Cat food** (retail listings checked 13 to 15 October 2026, published by a seller of some of the brands) [secondary] ([PetsCrazy](https://petscrazy.com.my/best-cat-food-in-malaysia-2026-simple-guide/))

- Whiskas 1.2 kg RM15 to RM17; SmartHeart 1.2 kg RM14 to RM16.
- Belif 2.5 kg RM42 to RM59; Royal Canin 2 kg RM77 to RM99; Hill's Science Diet 1.6 to 2 kg RM100 to RM123.

**Dog food** (undated retailer listings) [snippet]

- Pedigree is given as about RM25 to RM40 for about 2.5 kg, a blog estimate. ([PetsCrazy dog food guide](https://petscrazy.com.my/best-dog-food-in-malaysia-2026-simple-guide-for-pet-owners/))
- Royal Canin 10 kg: Medium Puppy RM210 ([JJ Pet Shop](https://jjpetshop.com.my/royal-canin-medium-puppy-10kg)); RM251.59 ([Petico](https://petico.my/collections/royal-canin-puppy)); Mature RM303 ([Bees Pets](https://m.bppetsfood.com/index.php?products_id=2933760&ws=showproducts)).

### Inferences
- Computed from the listings: supermarket dry cat food is about RM12 to RM14 per kg, and Royal Canin 2 kg about RM39 to RM50 per kg.
- Any in-product cost figure should show the source, date, species and whether it is subsidised, and let the user edit it.

### Gaps
- No official DVS clinic tariff was found.
- No primary-page price for budget or supermarket dog food, and none for standalone private deworming (a search summary mentioned RM10 to RM50 without identifying the listing).
- No prices specific to Sabah or Sarawak.

## 4. Law and payment rules for animal fundraising

### Takeaway
Act 200 requires a police licence for house-to-house and street or public-place collections in Peninsular Malaysia; its definition does not reach online appeals, and news and compliance sources say no online-donation permit currently exists. DuitNow QR merchant fees are set by each bank or e-wallet, and at least the TNG waiver ends on 31 December 2026 (a UOB waiver was also reported to end then).

### Cited Findings
**Collections: House to House and Street Collections Act 1947 (Act 200)**

Text from the Malay reprint with amendments to 1 January 2006, all sections extracted locally; it describes itself as a translation that is not authoritative legislation until so prescribed. [official page: state e-law portal] ([Akta 200](https://e-perundangan.pkns.gov.my/pdf/Pungutan%20Rumah%20ke%20Rumah.pdf))

- s.1(2): "Akta ini hendaklah dipakai bagi Semenanjung Malaysia sahaja." (Applies to Peninsular Malaysia only.)
- s.2(1): a collection ("pungutan") is an appeal to the public made by house-to-house visits or by soliciting in streets or other public places ("di jalan atau di tempat awam yang lain") to give money or property.
- s.3: no collection without the licence. Promoting one without a licence carries a fine up to RM5,000, up to two years' imprisonment, or both.
- s.4: apply to the police licensing officer (area police chief, or the Inspector-General). The officer may refuse or revoke, for example where too little of the proceeds would go to the stated purpose. A licence lasts at most one month and is renewable; refusals can be appealed within 14 days.
- s.8: offences without a specific penalty (including acting as an unlicensed collector) carry up to RM1,000, six months, or both; officers of an association are deemed liable unless they show otherwise. No general exemption for charities or animal groups appears in ss.1 to 9.

**Online appeals**

- No specific permit is required for online donation drives, and no online-fundraising law had passed at the review date. [secondary, reviewed 28 September 2026] ([DonorCARE](https://donorcare.my/resources/fundraising-rules-malaysia))
- In January 2026 the MACC chief was quoted saying there are no laws for crowdfunding, and calling for approval requirements. [snippet] ([Yahoo News Malaysia](https://malaysia.news.yahoo.com/crowdfunding-without-guardrails-macc-flags-032104454.html))
- The Registrar of Societies was reported as saying registered NGOs may collect public funds if their constitution permits; its 30% administrative-cost guideline is not legally binding. [secondary] ([DonorCARE](https://donorcare.my/resources/fundraising-rules-malaysia))
- The Registrar is reviewing rules for organisations handling public donations (reported 25 April 2026); proposals only. [secondary] ([DonorCARE](https://donorcare.my/resources/fundraising-rules-malaysia))
- Fundraising through a Securities Commission Social Exchange Platform is optional, caps operating costs at 20%, and requires among other things three years' operation and s.44(6) approval (SC-GL/4-2025). [secondary] ([DonorCARE](https://donorcare.my/resources/fundraising-rules-malaysia))

**Tax deduction and receipts**

- Donations are deductible only for organisations approved under s.44(6) of the Income Tax Act 1967, up to 10% of the donor's aggregate income; approval is by application. [snippet for the official page; the fetch failed] ([LHDN overview](https://www.hasil.gov.my/en/institutionsorganizationsfunds-primarily-is-not-for-profit/public-info/overview-in-relation-to-the-approval-of-the-dgir-under-subsection-44-6/))
- Approved organisations need LHDN-approved receipt formats; from 1 January 2026 a single donation over RM10,000 needs full donor details for e-Invoicing. [secondary] ([DonorCARE](https://donorcare.my/resources/fundraising-rules-malaysia))

**Animal Welfare Act 2015 (Act 772)** [official text, copy hosted by Global Animal Law, extracted locally] ([Act 772](https://www.globalanimallaw.org/downloads/database/national/malaysia/Malaysia-Animal-Welfare-Act-2015.pdf))

- Applies to Peninsular Malaysia and Labuan.
- s.15: activities in the Schedule need a licence; contravention carries a fine of RM15,000 to RM75,000, up to two years' imprisonment, or both.
- The Schedule lists, among others, animal boarding, breeding, "Animal rescue and rehabilitation", "Activities relating to animal pound and animal shelters", and "Strays controlling by any individual, organization or body corporate." No official confirmation of which activities are currently being enforced was obtained.
- Sabah has its own Animal Welfare Enactment 2015. [snippet] ([Sabah enactment](https://sagc.sabah.gov.my/sites/default/files/law/AnimalWelfareEnactment2015.pdf))

**DuitNow QR**

- Consumers pay no fee to use DuitNow QR for payments; merchants may pay a merchant discount rate set by their acquirer. [snippet] ([PayNet help centre](https://knowledgebase.paynet.my/hc/en-us/articles/49584785490201-Are-There-Any-Fees))
- A RM0.50 charge was described for transfers from one personal QR to another, not for merchant payments (PayNet clarification, 2023). [snippet; current status unconfirmed] ([PayNet 2023](https://paynet.my/press-release/2023/Clarifying-Recent-Headlines-Concerning-Imposition-of-DuitNowQR-Transaction-Fees-on-Traders-from-Nov-1.pdf))
- Bank Negara Malaysia said (2023) that major banks would keep waiving fees for micro and small businesses; Maybank, Public Bank, CIMB, Bank Islam and AmBank said they charged none "until further notice". [secondary] ([The Edge](https://theedgemalaysia.com/node/684378))
- Some providers charge up to 2.5% on selected transactions. [secondary] ([FMT, 11 December 2026](https://www.freemalaysiatoday.com/category/leisure/2026/12/11/tng-ewallet-last-among-e-wallets-to-end-merchant-qr-fee-waiver))
- TNG Digital charges a 0.5% merchant rate from 1 January 2027, with a full rebate for eligible merchants receiving RM4,000 or less per month. [secondary] ([FMT, 11 December 2026](https://www.freemalaysiatoday.com/category/leisure/2026/12/11/tng-ewallet-last-among-e-wallets-to-end-merchant-qr-fee-waiver))
- RHB: 0.35% (account or e-wallet funded) and 0.60% (card funded) from 26 October 2026. [snippet] ([Clearing Post](https://clearingpost.com/insights/rhb-revises-duitnow-qr-merchant-rates-from-26-october-as-malaysia-s-finance-mini/))
- PayNet set a temporary RM10,000 per-transaction limit on DuitNow Transfer and DuitNow QR. [snippet; the effective date in the result was unclear] ([PayNet FAQ](https://paynet.my/about-us/media-centre/press-release/faq-temporary-precautionary-measures-safeguarding-digital-payments.html))

### Inferences
- A digital-only campaign does not fall within Act 200's definition on its wording. This is a reading of the text, not legal advice. A printed QR used to solicit in a public place could be treated as street collection.
- "No permit found for online appeals" does not remove fraud, consumer, data-protection or society-constitution duties.
- A cost model should not assume zero DuitNow fees. It should state the acquirer and a rate, with a base sensitivity of 0% to 0.6% (the TNG and RHB rates above) and a high case up to 2.5% for selected transaction types.
- A product should not promise tax-deductible receipts unless the recipient holds s.44(6) approval.
- Using a personal DuitNow QR for individual rescuers raises both fee and trust questions; verification of the recipient is advisable.

### Gaps
- No rule on public collections in Sabah or Sarawak was found (Act 200 does not apply there).
- Act 200 amendments after 2006 and any subsidiary regulations were not checked.
- Whether an individual rescuer (not a registered society) may lawfully solicit online was not established from any primary source.
- Payment-intermediary licensing for a platform that holds or forwards donors' money (Bank Negara, Financial Services Act 2013) and personal-data duties were not researched.
- A search summary said UOB Malaysia waives account and e-wallet funded DuitNow QR fees until 31 December 2026 and charges 0.25% on card-funded ones, but its source page was not identified.
- PayNet's own fee pages could not be fetched (access refused), so current fee wording is unverified.
