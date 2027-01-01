# Predictive and causal evidence on pet adoption speed (as of December 2026)

Access labels used on each finding:
- **[FULL]** full article text read.
- **[PAGE]** web page read through a fetch tool that returns an extract or summary, not verbatim text.
- **[PARTIAL]** only part of the document read.
- **[ABS]** abstract or database record only.
- **[SNIPPET]** search-result summary only. Treat as unverified.

No request was sent to petfinder.my.

## Q1. What did top solutions of the Kaggle PetFinder.my Adoption Prediction competition (2019) score, what features did they use, and did any exploit leakage?

### Takeaway
Legitimate private-leaderboard scores sit around quadratic weighted kappa (QWK) 0.41 to 0.45. The original first-place team, BestPetting, was disqualified for hiding scraped test labels in its code.

### Cited Findings
Scores and features:
- The first-place private-leaderboard score is given as 0.45338. This comes from a third-party README, which does not say which team it belongs to or whether it is pre- or post-revision. **[PAGE]** [adoption_accelerator README](https://github.com/PedroMarkovicz/adoption_accelerator)
- A Kaggle write-up by team "kaggler-ja-wodori" is titled "1st Place Solution Summary" but says the team got 2nd on the private leaderboard. It mentions rank averaging, an "OptimizedRounder" threshold step, and dropping 15% of features by adversarial validation. Its scores were not retrieved. **[SNIPPET]** [Kaggle write-up](https://www.kaggle.com/competitions/petfinder-adoption-prediction/writeups/kaggler-ja-wodori-1st-place-solution-summary)
- Kaggle's thread announced the disqualification and a revised leaderboard, and commenters congratulate "ynktk" as first. **[SNIPPET]** [Kaggle discussion 125436](https://www.kaggle.com/competitions/petfinder-adoption-prediction/discussion/125436)
- 10th place: private score about 0.442 (inferred from a notebook filename). Best single LightGBM public score 0.471. **[PAGE]** [chizhu 10th-place repo](https://github.com/chizhu/kaggle-petfinder-adoption-prediction-10th-solution)
- 10th-place features: rescuer-level aggregates (mean fee, quantity sum and similar), breed cleaning and target encoding, description TF-IDF/SVD, NMF/LDA and count vectors, DenseNet121 image embeddings, image-metadata text, state population density (external data), and featuretools features. The ensemble used LightGBM, CatBoost, neural networks and linear regression, with tuned QWK thresholds. **[PAGE]** [same repo](https://github.com/chizhu/kaggle-petfinder-adoption-prediction-10th-solution)
- The same team used StratifiedKFold for LightGBM and GroupKFold by RescuerID for its ridge out-of-fold predictions. **[PAGE]** [same repo](https://github.com/chizhu/kaggle-petfinder-adoption-prediction-10th-solution)
- 27th place: public 0.484, private 0.43455. **[SNIPPET]** [NAKAMA repo](https://github.com/AtsunoriFujita/NAKAMA-PetFinder-Adoption-Prediction)
- A top-33% solution scored private QWK 0.40767. **[SNIPPET]** [heartkilla repo](https://github.com/heartkilla/PetFinder)

The BestPetting case:
- About 15,000 training and 4,000 test profiles. BestPetting took the $10,000 first prize. Thousands of scraped profiles were hashed and stored with their adoption times; 3,500 overlapped the test set. The code consulted the lookup about 10% of the time. **[PAGE]** [The Register, 2020](https://www.theregister.com/2020/01/21/ai_kaggle_cheat/)
- Benjamin Minixhofer, who finished sixth, found the code months later while helping integrate the winning solutions. Without the cheat the submission would have ranked about 100th. Kaggle permanently banned Pavel Pleskov, who apologised and offered to return the money. **[PAGE]** [The Register](https://www.theregister.com/2020/01/21/ai_kaggle_cheat/), [Vice](https://www.vice.com/en/article/kaggle-data-science-community-rocked-by-pet-adoption-contest-cheating-scandal)
- Vice reports the cheating score as 0.912 and the estimated clean score as 0.427526. **[PAGE]** [Vice](https://www.vice.com/en/article/kaggle-data-science-community-rocked-by-pet-adoption-contest-cheating-scandal)

### Inferences
- The 0.912 figure does not fit well with "labels used for about 10% of pets". Adding 10% true labels to a 0.43 model would not plausibly reach 0.91. Quote it only as Vice's figure and flag the conflict.
- The "1st place" title on a team that finished second is consistent with re-ranking after the disqualification. This was not confirmed.
- Public scores (0.47 to 0.48) ran above private scores (0.43 to 0.44), so public-leaderboard or in-sample figures overstate performance.
- Rescuer-level aggregates computed over train and test together use information a live single-listing system may not have. Do not assume competition QWK transfers to deployment.

### Gaps
- The official revised leaderboard (winner's name and score together) could not be read; Kaggle pages returned only titles to the fetch tool.
- The 2nd and 3rd place feature sets were not retrieved in detail.

## Q2. What AUC and accuracy do published models reach with honest validation, and do claims above 80% hold up?

### Takeaway
On PetFinder-style five-class adoption speed, accuracy is about 0.41 and QWK about 0.43 to 0.49. Claims above 80% exist mainly for a different, easier target or for a small synthetic dataset; none found is a validated above-80% adoption-speed model.

### Cited Findings
PetFinder adoption speed:
- A soft-voting ensemble reports QWK 0.4933 (threshold-optimised), QWK 0.4299 (argmax), accuracy 0.4096 and macro F1 0.3310 in 5-fold stratified CV on 14,993 rows. The README states that thresholds were fitted on the same folds they were scored on, which biases QWK upward. **[PAGE]** [adoption_accelerator](https://github.com/PedroMarkovicz/adoption_accelerator)

The synthetic Kaggle "Predict Pet Adoption Status" dataset (not PetFinder.my):
- The Kaggle listing is reported to describe the data as synthetic and made for education, with a binary `AdoptionLikelihood` target and `TimeInShelterDays` as a feature. The Kaggle page itself did not load for the fetch tool, and a GitHub project using the data does not mention that it is synthetic. **[SNIPPET]** [Kaggle listing](https://www.kaggle.com/datasets/rabieelkharoua/predict-pet-adoption-status-dataset)
- Islamiyah et al. 2025 (IJRES 14(3)) use a Kaggle dataset with 2,007 rows, a random 70/30 split, and binary adoption likelihood. Accuracy: decision tree 95.4%, random forest 95%, logistic regression and SVM 90.5%, naive Bayes 87.9%. RF AUC 0.99. **[PARTIAL]** [article PDF](https://ijres.iaescore.com/index.php/IJRES/article/download/21449/pdf)
- Another study on the 2,007-row data reports 92.53% test accuracy (decision tree). **[SNIPPET]** [Zhang 2025, HSET](https://drpress.org/ojs/index.php/HSET/article/view/28962)
- A GitHub project on the same data reports accuracy about 0.92 and ROC AUC about 0.90. **[PAGE]** [datalopes1/pet_adoption](https://github.com/datalopes1/pet_adoption)

Real shelter data (the repositories below are not peer reviewed):
- Long Beach shelter, all species including wildlife, train 2017 to 2022 and test 2023 to 2024: random forest ROC AUC 0.873. The target is whether the animal **left alive** (about 79% did), not adoption or speed. Including columns recorded during the stay raised AUC to 0.912. **[PAGE]** [Long Beach project](https://github.com/devstream-shilpa/cmpe255-animal-shelter-outcomes)
- Austin outcome classes (adoption, return, transfer, other), animal-grouped split: macro F1 0.588; forward-time 0.557. Austin-trained models scored 0.404 to 0.459 macro F1 on Sonoma data. Adoption-delay R² on log days was 0.150. **[PAGE]** [ronketer analysis](https://github.com/ronketer/animal-shelter-analysis)
- Austin binary adoption, time split: AUC about 0.77. A separate 30-day long-stay project expects a day-one ceiling near 0.75 to 0.80. **[SNIPPET]** [Ottitsch](https://github.com/Ottitsch/predict-animal-outcomes), [long-stay project](https://github.com/chienchien50425-alt/Long-Stay-Prediction-Austin-Animal-Shelter)

Peer-reviewed length-of-stay models:
- Bradley and Rajendran 2021 (BMC Vet Res), 114,256 dogs and cats from several US shelters and portals, random 80/20 split. Gradient boosting average precision 0.59, recall 0.60, F1 0.58. Classes: low (returned or adopted under 8 days), medium (9 to 42 days), high (43 to 365), very high (euthanised). Random forest had higher average recall (0.647) than gradient boosting. **[PAGE]** [PMC7863531](https://pmc.ncbi.nlm.nih.gov/articles/PMC7863531/)
- Zadeh et al. 2022 (Expert Systems with Applications): ensemble average squared error 1.156 (in weeks). Age, breed, quantity and sterilisation mattered most. Text topics helped regression and gradient boosting only. **[ABS]** [doi](https://doi.org/10.1016/j.eswa.2022.117596)
- Rabbit length of stay (n = 1,203 adopted, British Columbia): linear model adjusted R² 0.18. **[ABS]** [doi](https://doi.org/10.1371/journal.pone.0300633)

### Predictor effect sizes (observational unless stated)

Age, sex, breed, size, colour:
- Guelph cats, Cox model: exotic breeds had 64% shorter stays than domestic shorthairs; males 20% shorter than females; adults 13% shorter than kittens (stay counted from admission, not availability). **[ABS]** [Janke 2017](https://doi.org/10.1016/j.prevetmed.2017.10.007)
- Shelter cats (n = 645, 31 shelters): stay 37 days for interactive, 51 approachable, 119 unapproachable; about 4 more days per year of age. **[ABS]** [Brown and Stephan](https://doi.org/10.1080/10888705.2020.1733574)
- No-kill shelter cats: younger, lighter and male cats left faster; mean stay 61.2 days. **[ABS]** [Brown and Morgan](https://doi.org/10.1080/10888705.2014.971156)
- Dogs at two no-kill shelters: stay rose with age; medium dogs stayed longest; colour and sex had no effect. **[ABS]** [Brown et al. 2013](https://doi.org/10.1080/10888705.2013.740967)
- Urban cat shelter (n = 2,584): surrender reason and coat colour mattered; white cats stayed longer than black, contrary to earlier reports. **[ABS]** [Miller 2019](https://doi.org/10.3390/ani9110940)
- Sonoma refit: adoption delay +64.8% for pit bull type labels and +9.1% for black colouring. **[PAGE]** [ronketer](https://github.com/ronketer/animal-shelter-analysis)

Behaviour and perceived cuteness:
- Dogs (n = 289): leaning or rubbing on the kennel wall added 30 days median stay, facing away 15 days, standing 7 days. **[ABS]** [Protopopova 2014](https://doi.org/10.1371/journal.pone.0114319)
- Dogs (n = 975): "dangerous" ratings on food guarding and dog-meeting tests predicted longer stays. **[ABS]** [McGuire 2021](https://doi.org/10.3390/ani11113272)
- Cats (n = 165): subjective cuteness was the only significant variable, and effects were weaker than hypothesised. **[ABS]** [Jack and Carroll 2022](https://doi.org/10.3390/ani12111461)

Photos:
- 468 adopted black Labrador-type dogs: overall photo quality had the largest effect. Eye contact, standing, outdoor location, correct size and sharpness helped; cage, bandana and visible tongue had no effect. **[ABS]** [Lampe and Witte](https://doi.org/10.1080/10888705.2014.982796)
- From the same study, young dogs averaged 43 days with poor photos and 14 with great ones; the adult trend was not significant. **[PAGE, secondary summary]** [Shelter Insights](https://shelterinsights.org/adopted-faster/)
- Australian PetRescue, 8,322 dogs: median stay 17.9 days. Most effect sizes were below 0.2. Indoor or kennel backgrounds beat natural ones; closed mouth and floppy ears helped; accessories added about 4 days; copyrighted (professional) photos went with longer stays. Blurry photos were excluded. Only rehomed dogs were analysed. **[FULL]** [Nakamura 2020](https://doi.org/10.3390/ani10010152)

Description text:
- 70,733 dogs: mean stay 35.4 days (median 18). "Lively", "eager", "clever", "independent" and "make you proud" went with shorter stays; "only dog", "dominant", "sensitive" and "happy-go-lucky" with longer. **[ABS]** [Nakamura 2019](https://doi.org/10.3390/ani9070464)
- UK cats (n = 4,460): third-person profiles had shorter stays than first-person; names had no effect. **[ABS]** [Rix 2020](https://doi.org/10.3390/ani11010062)
- Petfinder profiles (184,805 and 676,004): more analytic writing and fewer social words went with adoption and shorter time online. An MTurk experiment (n = 987) found higher stated intent to adopt, not real adoptions. **[ABS]** [Markowitz 2019](https://doi.org/10.1111/jasp.12647)
- The university press release puts the experimental effect at nearly 6% for adoption intent and calls it small. **[PAGE]** [UO news](https://news.uoregon.edu/content/writing-better-pet-adoption-ads-could-prevent-euthanasia)

### Inferences
- Above-80% accuracy on the synthetic data says nothing about real adoption. It is small, artificial, randomly split, and includes days in shelter as an input, which would not be known for a new listing.
- Honest AUC above 0.80 is possible for easy targets such as live outcome across species, where species and intake condition carry much of the signal. It is not comparable to "will this pet be adopted quickly".
- Low R² (0.15 to 0.18) and QWK below 0.5 suggest listing and intake attributes explain only a modest share of adoption speed.
- Nakamura and Lampe disagree on backgrounds (kennel or indoor versus outdoor), so background advice is not settled.
- Random splits, repeat animals, and censored or euthanised animals coded as classes are common ways these figures can mislead.

### Gaps
- No peer-reviewed adoption model with a temporal split and a reported AUC was found.
- Little usable effect-size evidence was found for season, adoption fee level as a predictor, or inquiry counts in dogs and cats.
- Effect sizes for most abstract-only studies (hazard ratios, confidence intervals) were not retrieved.

## Q3. Does early engagement (views, clicks, inquiries in first days) predict adoption time, and by how much?

### Takeaway
Clicks are associated with shorter availability, but no study found tests first-days views, clicks or inquiries as a forward predictor. No trustworthy "by how much" figure was found.

### Cited Findings
- Cats at one managed-intake shelter: Petfinder clicks per day correlated negatively with length of availability; age correlated with longer availability and fewer clicks; toys in photos were the only photographer-controlled factor linked to clicks. No correlation size in the abstract. **[ABS]** [Workman and Hoffman 2015, JAAWS](https://consensus.app/papers/details/w:feb94d68-4556-461f-9f10-61387a7b92d5/?utm_source=claude_code)
- The related thesis used 892 adopted cats from SPCA Serving Erie County. **[ABS]** [Workman thesis](http://hdl.handle.net/1951/72435)
- A randomised online experiment (680 participants) found photo background did not change profile link clicks (4.74% of slides were clicked). **[ABS]** [Lamb 2021](https://doi.org/10.1371/journal.pone.0255551)

### Inferences
- Clicks per day in Workman is an average over the whole listing, not an early window. Its denominator depends on listing duration and age confounds it, so it cannot be read as early predictive power.
- A first-72-hours engagement model would need timestamped view and inquiry logs. No public dataset with these was identified in this literature pass.

### Gaps
- No study of first-week engagement and time to adoption was found. Searches covered OpenAlex, Consensus and web search, not every database.
- No study quantifying inquiries or applications as predictors was found.

## Q4. Which interventions have causal evidence of speeding adoption?

### Takeaway
No verified randomised field trial was found showing that better photos, rewritten descriptions or fee waivers shorten time to adoption. The evidence is mostly before/after, campaign or staff-selected comparisons.

### Cited Findings
Fees:
- Municipal NSW shelter (479 dogs, 8 campaigns): 48-hour-or-shorter flash sales raised daily adoptions 204% versus non-campaign periods; one flash sale had higher returns. Discounted dogs had longer stays, likely because they were already long-stay dogs. **[ABS]** [Qiu 2026](https://doi.org/10.3390/ani16020321)
- Australian free adoption drive for adult cats: 137 rehomed, weekly adoptions up 533%, outcomes similar to full-fee adopters. It was promoted through mixed media, so price and publicity are confounded. **[ABS]** [Crawford 2017](https://doi.org/10.3390/ani7120092)

Labels:
- After one New York organisation removed breed labels, median dog stay fell from 30.3 to 19.0 days (-37.3%), comparing 16 months before and after (n = 987 and 1,259). Return rate stayed at 6%. **[ABS]** [Cohen 2020](https://doi.org/10.1371/journal.pone.0238176)

Outings and short foster stays:
- 51 US shelters, 1,955 intervention and 25,946 comparison dogs. Staff chose participants (not randomised). The headline 5.0 times (outings) and 14.3 times (fosters) are inverted relative risks for adoption versus euthanasia, loss or death in care, not overall adoption odds. Intervention dogs were also more likely to still be in care at follow-up (relative risk ratios about 2). **[PARTIAL page]** [Gunter 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10668817/)

Dog-adopter interaction:
- A toy-preference test followed by a structured meeting is reported to increase adoptions. Assignment method and effect size were not verified. **[ABS, metadata; abstract text seen only as a search snippet]** [Protopopova 2016](https://doi.org/10.1016/j.applanim.2015.12.003)
- The university press release reports about 250 dogs in the first study and "a discernable increase", with no figures. **[PAGE]** [ScienceDaily](https://www.sciencedaily.com/releases/2016/11/161103151956.htm)

Photos and descriptions:
- Evidence is observational on real outcomes ([Lampe](https://doi.org/10.1080/10888705.2014.982796), [Nakamura](https://doi.org/10.3390/ani10010152)) or experimental only on ratings, clicks or stated intent ([Lamb](https://doi.org/10.1371/journal.pone.0255551), [Markowitz](https://doi.org/10.1111/jasp.12647)).

### Inferences
- The most promising candidate for a controlled field effect is the Protopopova 2016 intervention. Read the full text before calling it causal.
- A product claim such as "a better photo gets your pet adopted faster" should be worded as an association.
- A randomised A/B test of listing changes, with time to adoption as a censored outcome, would fill the clearest gap.

### Gaps
- No randomised field test of listing photos or description text with real adoption outcomes was found.
- No randomised fee-waiver trial was found.
