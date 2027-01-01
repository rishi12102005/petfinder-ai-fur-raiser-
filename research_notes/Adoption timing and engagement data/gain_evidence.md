# Measured accuracy gains for time-to-adoption and listing-speed prediction

Compiled 31 December 2026. Adds only to the earlier notes in `research_notes/Pet adoption datasets and evidence/`. No request was sent to petfinder.my. Nothing was downloaded as a dataset.

Access tags: **[FULL]** text read; **[PAGE]** page read through a fetch tool that returns an extract; **[ABS]** abstract or database record; **[SNIPPET]** search summary, unverified; **[LOCAL]** this project's own unpublished work.

## What AUC or error gains are reported, on what split, and is there leakage risk?

### Takeaway
No study was found that measures how much first-days views or enquiries improve time-to-adoption prediction. The only pet-domain measured gains found are this project's own time-split shelter runs. Timing and shelter-load features add about +0.016 AUC; reaching +0.02 to +0.03 needs a change of method (censored survival training on all intakes). The large published gains come from other markets, where the early signal is often part of the target.

### Cited Findings

#### Pet data: listing dates, demand, shelter history
The first two bullets are scored only on animals eventually adopted (n = 5,603 and 1,715), a filter that is not known at intake. The survival step also trains on all intakes (Austin 69,060 against 33,625 adoptions), so it changes method and training data rather than adding a timing signal.

- **[LOCAL]** Austin, trained 2016 to 2021, tested on 2023 (n = 5,603 adoptions). ROC AUC: static intake profile 0.7557; plus exact intake timestamps 0.7626; plus past-only shelter load and speed features 0.7716; plus right-censored survival over all exits 0.7864 (+0.0307, 95% CI 0.0251 to 0.0365). Time split with a one-year gap; features use only earlier events. — [local temporal study](file:///D:/petfinder-ai-fur-good/docs/PRIORITY12_SHELTER_TEMPORAL.md)
- **[LOCAL]** Long Beach, tested on 2024 (n = 1,715): 0.6871, 0.6951, 0.7028, 0.7073 for the same four steps. The survival step is +0.0202 (CI 0.0030 to 0.0384). The timestamp and load steps alone have intervals that include zero. — [same](file:///D:/petfinder-ai-fur-good/docs/PRIORITY12_SHELTER_TEMPORAL.md)
- **[LOCAL]** Day-7 update on animals still waiting, without any views or enquiries: AUC 0.7412 to 0.7457 (Austin, n = 4,628) and 0.6676 to 0.6798 (Long Beach, n = 1,495). The day-0 baseline is scored on the same still-waiting subset. — [same](file:///D:/petfinder-ai-fur-good/docs/PRIORITY12_SHELTER_TEMPORAL.md)
- **[LOCAL]** Sonoma time split: AUC 0.7185 profile, 0.7093 intake, 0.7231 intake plus historical activity. Among animals present at day seven, the week model scored 0.7160 against 0.7217 for history. — [local external audit](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md)
- **[PAGE]** Austin four-class outcome type (not speed): gradient boosting macro F1 0.588 on an animal-grouped split; 0.557 on a forward-time split (model for the second figure not specified). Occupancy and intake volume were included, but no ablation isolates them. — [ronketer analysis](https://github.com/ronketer/animal-shelter-analysis) (not peer reviewed)
- **[ABS]** A 2026 Sonoma dog study reports ROC AUC above 0.91. The target is adoption versus euthanasia only, with other outcomes removed, so it is not adoption speed and gives no added-signal comparison. — [Shamroukh 2026](https://doi.org/10.4236/vp.2026.124037)

#### Early engagement
- **[SNIPPET]** Zillow reports that homes with more first-week page views sell faster (more than 280 views: about three times as likely to sell in 60 days as fewer than 100). This is an association, not a model accuracy gain. The page returned HTTP 403, so it was not read. — [Zillow research](https://www.zillow.com/research/home-characteristics-time-on-market-9937) (analogue: housing)
- **[SNIPPET]** StreetEasy: among homes that sold, the most-viewed third in week one took a median 46 days to contract, the least-viewed third 76. Descriptive, sold homes only, page returned HTTP 403. — [StreetEasy](https://streeteasy.com/blog/more-views-saves-help-nyc-homes-sell/) (analogue)
- **[ABS]** Italian housing ads with timed clicks and contact-form use: low online interest relative to neighbourhood predicts longer time on market and more price cuts. The abstract gives no AUC or error gain. — [Pangallo et al. 2018](https://consensus.app/papers/details/w:8962aa26-babc-4925-9d4a-c973e7c891a5/?utm_source=claude_code) (analogue, peer reviewed)
- **[FULL, extracted passages]** Kickstarter success, 5-fold CV: static features give 76.4% accuracy and AUC 0.838. Adding pledge-series features from the first 10% of the campaign gives 83.6% accuracy against 75.3% with none. No matching AUC was extracted. The 75.3% and 83.6% figures come from a different feature setup (the comparison with and without Twitter features) from the 76.4% and 0.838 static result, so do not subtract across them. — [Tran et al. 2016](https://arxiv.org/pdf/1607.06839) (analogue, crowdfunding)
- **[FULL, extracted passages]** Kickstarter: money pledged by 15% of campaign duration predicts success with more than 85% accuracy; a combined pledge and social predictor passes 76% four hours after launch. The 68% static baseline is taken from an earlier paper (Greenberg et al.), so it is not a like-for-like delta. — [Etter et al. 2013](https://infoscience.epfl.ch/record/189675/files/etter2013cosn.pdf?version=1) (analogue)
- **[ABS]** Facebook video popularity: early views plus visual features did best with random forest. The abstract gives no figures, and the target is final views. — [Dalmoro and Musse 2022](https://doi.org/10.5753/jbcs.2022.2216) (analogue)

#### Price or demand relative to comparable listings
- **[FULL, extracted passages]** Used-car time to sale (563,479 listings, sold and censored): replacing raw asking price with price divided by model-predicted price raises Harrell concordance from 0.584 to 0.593 (Cox, five-fold out-of-fold; baseline models use 512,965 listings and 471,169 sale events) and from 0.613 to 0.626 (random survival forest, out-of-bag). Random rather than time-based evaluation. — [Granát and Vékás 2026](https://real.mtak.hu/247298/1/epj_survival.pdf) (analogue)

#### LLM-extracted or embedded text features
- **[PAGE]** Stratified 5-fold CV AUC. Kickstarter (80K): tabular 0.7444; plus TF-IDF 0.7528; plus MiniLM embeddings 0.7572; plus LLM features 0.7639; all three 0.7692 (+0.0195 for LLM features and +0.0248 for all text features over tabular). Amazon Books (80K): 0.7611; 0.8248; 0.8201; 0.8366; 0.8510. Stack Overflow (60K): 0.8544; 0.9468; 0.9510; 0.9320; 0.9700. No leakage check is discussed. — [Barlier et al. 2026, preprint](https://arxiv.org/html/2609.21894) (analogue; none is time to sale)
- **[ABS]** Oslo house price (9,842 sales): GPT-extracted features added to XGBoost improved RMSE by 24.31% and MAPE by 15.25%. Target is price, not selling speed; split not stated in the abstract. — [Faxvaag et al. 2025](https://consensus.app/papers/details/w:efb02d27-d646-4388-9aec-616d72baac0c/?utm_source=claude_code) (analogue)
- **[PAGE, negative]** Adding RoBERTa or GPT-2 embeddings to tree ensembles on small and medium tabular datasets: across 24 dataset and classifier pairs, AUC fell in 18 and rose in 6, using the best subset by accuracy from Table 2. The tally was produced by the fetch tool from the table and the paper's abstract describes the results more favourably ("often enhances"), so re-read the table before quoting. The datasets are ordinary tabular benchmarks (for example Adult, Covertype, Titanic), so the embeddings appear to be built from the table's own columns, not separate free text. This is not evidence against using listing descriptions. — [2411.01645v2 table](https://arxiv.org/html/2411.01645v2), [abstract](https://arxiv.org/abs/2411.01645)

#### Seen but with no usable comparison
- **[ABS]** Recent pet adoption classifiers were not assessable for added-signal gains from the records read. — [Liang 2022](https://doi.org/10.1117/12.2627583), [Naseer et al. 2026](https://doi.org/10.1007/978-3-032-41311-6_26) (the second record had no abstract)

### Inferences
- For this project, a realistic expectation from dates, shelter load and censoring is a few hundredths of AUC, based on foreign shelter data. It cannot be assumed to transfer to PetFinder.my.
- The PetFinder.my 2019 training file has no listing date, posting history timestamp, view or enquiry column (header checked locally), so season, demand and early-engagement features cannot be built or tested on it.
- Crowdfunding gains overstate what views would do for adoption, because early pledges are a part of the quantity that defines success.
- Any early-window model must be trained and compared only on listings still open at the end of the window. Views or clicks averaged over the whole listing leak its duration.
- The LLM-feature preprint searched for features using model errors and reports cross-validation on the same data. Selection bias is possible.
- Large relative error improvements on price (Oslo) do not imply similar gains on speed, which depends on unobserved demand.
- The local temporal document says its gains are "10x to 15x" larger than distillation gains on PetFinder.my. Those are deltas on different datasets and targets, so that ratio should not be quoted.

### Gaps
- No pet study measuring the AUC or error gain from first-days views, enquiries or applications was found. Searches used OpenAlex, Consensus and web search, not every database.
- No rental or classifieds study with a with-versus-without engagement comparison and stated split was found.
- No measured gain from poster or rescuer history on an adoption-speed target was found in published work.
- No LLM-text-feature ablation for adoption speed or listing duration was found.

## Does transfer learning from a different country's shelter data help? Any negative results?

### Takeaway
No published positive result for cross-country shelter transfer was found. The evidence found is negative: this project's US-to-Malaysia test was near chance, and another analysis lost performance moving between two US shelters.

### Cited Findings
- **[LOCAL, negative]** A Sonoma County model applied to Malaysian listings scored AUC 0.526. A 10% blend changed the baseline from 0.73128 to 0.73091 (grouped out-of-fold, 12,760 listings). Only species, age and black/white colour were shared, and intake and publication start different clocks. — [local external audit](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md)
- **[LOCAL, negative]** Pooled leave-one-shelter-out AUC on the ASU foster data (1,188 dogs, 19 shelters; target is an in-shelter days proxy) was 0.4491 using animal characteristics. — [same](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md)
- **[PAGE, negative]** Austin-trained outcome-type models tested on Sonoma scored macro F1 0.404 with all features and 0.459 after removing calendar and shelter-state features, against 0.588 within Austin. Shelter context helped at home and hurt transfer. — [ronketer analysis](https://github.com/ronketer/animal-shelter-analysis)
- **[ABS and FULL extracted passages, positive, not shelter data]** Deep tabular models pretrained on upstream data are reported to beat gradient boosting when task data are scarce, on a medical benchmark. The paper text shows the strongest advantage at 4 to 20 downstream samples. — [Levin et al.](https://arxiv.org/abs/2206.15306), [PDF](https://arxiv.org/pdf/2206.15306)
- **[ABS, positive, not shelter data]** CARTE, pretrained on unmatched tables, is reported to outperform baselines including tree models and to let bigger tables help a small one. — [Kim et al. 2024](https://proceedings.mlr.press/v235/kim24d.html)
- **[ABS]** Tree-based models remain state of the art on medium-sized tabular data of about 10,000 samples. — [Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815)

### Inferences
- Levin et al. also report an advantage over gradient boosting at all downstream data levels they tested, not only the smallest.
- At about 15,000 labelled rows the project is far outside the few-sample regime where tabular pretraining showed its clearest advantage.
- The near-chance Sonoma result does not rule out other transfer methods. It does show that the shared columns carried little usable ranking signal.
- Text or image pretraining is a separate matter from shelter-data transfer and was not assessed here (see the earlier image-model notes for licences).

### Gaps
- No study of transferring a text model trained on one country's pet listings to another was found.
- No published cross-country tabular transfer experiment on shelter data was found.

## What is the best published result on PetFinder.my Adoption Prediction evaluated without the leaks (grouped by rescuer)?

### Takeaway
The competition's test set shares no rescuer with its training set, so clean private-leaderboard scores are already rescuer-disjoint. The best attributable figure found is quadratic weighted kappa of about 0.442 (10th place, inferred from a filename); a higher 0.45338 is cited without a team or leaderboard revision and may be the disqualified entry.

### Cited Findings
- **[LOCAL, computed]** In the local copy of the competition files, train has 14,993 rows from 5,595 rescuers, test has 3,972 rows from 1,518 rescuers, and the overlap is 0 rescuers and 0 rows. — computed from [train.csv](file:///D:/petfinder-ai-fur-good/data/petfinder-adoption-prediction/train/train.csv) and [test.csv](file:///D:/petfinder-ai-fur-good/data/petfinder-adoption-prediction/test/test.csv)
- **[PAGE]** A first-place private score of 0.45338 is cited in a third-party README, which does not say which team or leaderboard revision it belongs to. It may be the disqualified entry; one search for the score and team name did not settle it. — [adoption_accelerator](https://github.com/PedroMarkovicz/adoption_accelerator)
- **[PAGE]** 10th place: private about 0.442, inferred from a notebook filename. — [chizhu repository](https://github.com/chizhu/kaggle-petfinder-adoption-prediction-10th-solution)
- **[SNIPPET]** 27th place: public 0.484, private 0.43455. — [NAKAMA repository](https://github.com/AtsunoriFujita/NAKAMA-PetFinder-Adoption-Prediction)
- **[PAGE]** The 10th-place team used GroupKFold by RescuerID only for a ridge out-of-fold input and StratifiedKFold for LightGBM. No cross-validation scores are reported. — [chizhu repository](https://github.com/chizhu/kaggle-petfinder-adoption-prediction-10th-solution)
- **[PAGE]** The disqualified winner's leak was scraped test labels hidden in code. — [The Register](https://www.theregister.com/2020/01/21/ai_kaggle_cheat/)
- **[PAGE, not comparable]** Stratified (not grouped) 5-fold QWK of 0.4933 with thresholds fitted on the scoring folds, or 0.4299 without. — [adoption_accelerator](https://github.com/PedroMarkovicz/adoption_accelerator)

### Inferences
- Stratified cross-validation on the training file puts the same rescuer on both sides of a fold, so it should not be compared with private-leaderboard scores or with grouped results.
- Leaderboard solutions may compute rescuer aggregates over train and test together. That uses information a live single-listing system would not have, so 0.45 is likely optimistic for deployment.
- The split is rescuer-disjoint but not time-based (the files carry no dates), so performance on future listings is still unmeasured.

### Gaps
- No published GroupKFold-by-RescuerID cross-validation score for a strong 2019-competition model was read. Unread lead: the notebook `zakirkhanaleemi/furfund-models` (StratifiedGroupKFold, ordinal QWK thresholds, no score recorded) is listed in the [local competition dump](file:///D:/petfinder-ai-fur-good/KAGGLE_COMPETITION_VERIFIED_DUMP.md). The same dump records `adrianmcmahon/ai-fur-good-who-needs-funding-most-starter-eda` as showing AUC 0.816 random against 0.763 grouped, which was not checked against the notebook.
- This project's own grouped out-of-fold AUC is 0.73128 ([local, unpublished](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md)). It is for a binary long-wait target, so it is not comparable with QWK.
- The official revised leaderboard could not be read, so the team behind 0.45338 is unconfirmed.
