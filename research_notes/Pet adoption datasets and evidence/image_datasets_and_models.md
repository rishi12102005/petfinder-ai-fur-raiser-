# Pet image, engagement datasets and browser-usable pretrained models (checked 30 December 2026)

How to read the tags:

- **[publisher page]** means a page from the publisher, author or host was fetched in this research. The fetch tool returns a model-written summary, so licence text quoted here should be re-read at the source before it is relied on.
- **[API/card]** is a Hugging Face model card or metadata record. A licence tag there is the uploader's statement.
- **[snippet only]** was seen only in a search result summary.
- **[local audit]** is carried over from this project's own December 2026 notes and was not re-verified.

"Verdict" is a judgement for a competition entry that must avoid non-commercial inputs: usable, unclear, or excluded. It is not legal advice. No request was sent to petfinder.my.

## Which image and engagement datasets have real human or platform labels and a clear licence?

### Takeaway
No public dataset was found that combines pet listing photos, a real adoption or engagement outcome, and an open licence that permits commercial use. The two real-outcome pet sets (PetFinder.my Adoption Prediction and Pawpularity) are limited by Kaggle competition rules to non-commercial and academic use, apart from the competition itself, while openly licensed image sets carry breed, class or generic quality labels. The nearest open match is Taiwan's adoption open data (status and adoption dates, Open Government Data License v1.0), but it holds no photo files, photo rights are unclear and it is not Malaysian.

### Cited Findings

**(a) Popularity, engagement, aesthetic, quality and adoption-listing data**

| Dataset | Size and labels | Licence and provenance | Verdict and usefulness for days-to-adoption | Tag and source |
|---|---|---|---|---|
| PetFinder.my Adoption Prediction (Kaggle, 2019) | TFDS mirror lists 58,311 train and 14,465 test images; historical AdoptionSpeed classes 0 to 4 | Competition rules; the AI Fur Good host permits historical Kaggle-hosted PetFinder data | Usable inside this competition, not redistributable. The only direct outcome label found | [local audit] [alternative datasets note](file:///D:/petfinder-ai-fur-good/docs/ALTERNATIVE_PET_QUALITY_DATASETS_RESEARCH.md), [TFDS](https://www.tensorflow.org/datasets/catalog/pet_finder) |
| PetFinder Pawpularity (Kaggle, 2021) | 9,912 images in the local cleaned corpus; platform popularity score plus human photo flags (Blur, Occlusion, Info, Collage and others) | Competition rules | Usable within rules. Popularity is not adoption time | [local audit] [Kaggle data page](https://www.kaggle.com/c/petfinder-pawpularity-score/data) |
| Taiwan Ministry of Agriculture Animal Adoption (data.gov.tw 85903) | 28 fields: species, sex, body type, colour, age, sterilisation, status, adoption dates, shelter, picture-name and album-update fields | Open Government Data License v1.0. The dataset holds picture references, not photo files; photo rights are not addressed on the page | Metadata usable; photos unclear. Closest open shelter source found, but Taiwan, not Malaysia | [publisher page] [data.gov.tw](https://data.gov.tw/en/datasets/85903) |
| PetRescue Australia study photos (Animals, 2020) | 8,332 dogs; volunteer and staff photo attribute scores; length of stay | Article is CC BY; data only on request from PetRescue under confidentiality criteria | Excluded as a public dataset. Strong as published evidence | [publisher page] [PMC7022657](https://pmc.ncbi.nlm.nih.gov/articles/PMC7022657/) |
| KonIQ-10k | 10,073 images; crowd mean opinion scores on technical quality | Page says only "freely available to the research community"; no formal licence; image origin not stated on page | Unclear. Generic quality, not pet or adoption | [publisher page] [KonIQ](https://database.mmsp-kn.de/koniq-10k-database.html) |
| SPAQ | 11,125 smartphone photos; human quality score, five attribute scores, EXIF, scene category including "animal" | No licence or terms in the repository README | Unclear | [publisher page] [SPAQ](https://github.com/h4nwei/SPAQ) |
| AVA | About 255,000 DPChallenge photos; aesthetic score distributions | No explicit licence found; mirror tags (for example Apache-2.0 on one Hugging Face copy) are not from the authors | Unclear, treat as excluded | [snippet only] [Academic Torrents](https://academictorrents.com/details/71631f83b11d3d79d8f84efe0a7e12f0ac001460), [mirror card](https://huggingface.co/datasets/trojblue/AVA-Huggingface) |
| LIVE In the Wild | 1,162 mobile photos; about 175 ratings each | Use permitted with full copyright notice and attribution; access request | Unclear for commercial use; generic quality only | [local audit] [LIVE](https://www.colorado.edu/lab/live/live-wild-image-quality-challenge-database) |
| VizWiz quality issues | 39,181 photos; five crowd ratings for blur, brightness, framing, obstruction | No specific data licence on the quality page | Unclear; no pet subset | [local audit] [VizWiz](https://vizwiz.org/tasks-and-datasets/image-quality-issues/) |
| Kwentar Blur | 1,050 images in sharp, defocus, motion triplets | CC0 | Usable, but local test transferred weakly (AP 0.127 on Pawpularity blur labels) | [local audit] [source](https://github.com/Kwentar/blur_dataset) |
| SMPD / SMP Challenge (Flickr popularity) | Social media popularity benchmark; not pet-specific | Image-set terms not retrieved; the sibling SMP-Video set requires a separate request for commercial use | Unclear; not pet or adoption data | [snippet only] [SMP-Video card](https://huggingface.co/datasets/smpchallenge/SMP-Video), [TPIC2017](https://social-media-prediction.github.io/TPIC2017) |
| nano-catana cat annotations | 58,114 annotations; vision-language-model flags, not human labels | Mixed or unclear image rights | Excluded | [local audit] [card](https://huggingface.co/Padakovec/nano-catana-v2) |
| VetXRay | 9,882 radiographs; expert quality labels | CC BY 4.0 | Wrong modality | [local audit] [paper](https://www.nature.com/articles/s41597-026-08902-9) |
| `drzraf/petfinder-dogs` (Hugging Face) | Dog images | Name indicates PetFinder-derived listings; rights and collection method not established | Excluded on provenance risk | [local audit] [external data audit](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md) |

**(b) General pet image datasets**

| Dataset | Size and labels | Licence and provenance | Verdict and usefulness | Tag and source |
|---|---|---|---|---|
| Oxford-IIIT Pet | 7,349 cat and dog photos; 37 breeds, head box, segmentation | CC BY-SA 4.0; original image copyright stays with owners | Usable with attribution and share-alike. Breed or crop features only | [local audit] [VGG](https://www.robots.ox.ac.uk/~vgg/data/pets/) |
| Open Images V7 (cat, dog classes) | About 9M images in total; labels and boxes | Annotations CC BY 4.0; images listed as CC BY 2.0, each to be verified by the user | Usable with per-image checks. Species and detection only. The clearest licence found for a large source | [publisher page] [facts page](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) |
| Stanford Dogs | 20,580 images, 120 breeds, boxes | No licence on page; built from ImageNet images and annotations | Excluded (ImageNet-derived) | [publisher page] [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/main.html) |
| Tsinghua Dogs | 130 breed classes; head and body boxes; 2.5 GB low-resolution, 38.8 GB high | No licence or terms on the download page | Unclear | [publisher page] [ThuDogs](https://cg.cs.tsinghua.edu.cn/ThuDogs/) |
| PetFace | 257,484 individuals, 13 animal families; identity and breed (size from search summary) | "for non-commercial research purpose only" (dataset, code and models) | Excluded | [publisher page] [GitHub](https://github.com/mapooon/PetFace) |
| AFHQ (in StarGAN v2) | Animal faces | CC BY-NC 4.0 | Excluded | [publisher page] [StarGAN v2](https://github.com/clovaai/stargan-v2) |
| DogFLW | Dog facial landmarks on Stanford Dogs images | Available from the author on reasonable request; ImageNet lineage | Excluded | [snippet only] [paper](https://arxiv.org/html/2405.11501v1) |
| CREMD (dog emotion, 2026 preprint) | 923 video clips; 12,794 annotations of happy, angry, fearful, neutral | Planned release for research after acceptance, with terms that prohibit commercial use | Excluded | [publisher page] [arXiv](https://arxiv.org/html/2602.15349v1) |
| Roboflow "Dog Emotion Images" | Aggressive, anxiety, fear, happy | Listed as CC BY 4.0; image provenance unknown | Unclear | [snippet only] [Roboflow](https://universe.roboflow.com/dog-emotion-classification-rp9gv/dog-emotion-images-gvp88) |
| Dog100K | About 103,508 dog image and caption pairs | MIT tag; image-level rights unverified | Unclear | [local audit] [card](https://huggingface.co/datasets/choucsan/Dog100K) |
| Dogs vs Cats (Kaggle) | 25,000 train images; species | Competition rules | Unclear; species only | [local audit] [Kaggle](https://www.kaggle.com/competitions/dogs-vs-cats/data) |

### Inferences
- Breed, emotion or body-condition labels would be indirect features. Adoption listings already state age and breed, so an image classifier mostly re-derives structured fields.
- A licence on annotations or on a repository does not clear the underlying photographs. This applies to Oxford, Open Images, Dog100K and Roboflow.
- A new human-labelled set on openly licensed photos is the only route found to clean photo-quality labels. It would not supply adoption outcomes.

### Gaps
- No public, licensed dog or cat body condition score photo dataset was found. The related work seen used private or unreleased images ([search result: Gant et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4719652/), [Graff et al. 2025](https://www.frontiersin.org/journals/veterinary-science/articles/10.3389/fvets.2025.1604557/full)).
- No pet age or health-from-photo dataset with a verified open licence was found. Skin disease sets were not searched.
- PARA (aesthetics), the Cat facial landmark set and the SMPD image terms were not verified.
- Whether Taiwan shelter photos referenced by dataset 85903 carry the same open licence is unknown.

## Is there any evidence that any of them improves adoption-speed prediction?

### Takeaway
Photos and photo scores show a small gain over listing fields in self-reported experiments, and photo traits are associated with adoption speed in two observational dog studies. Pawpularity is the only catalogued image dataset with any evidence of a gain (+0.021 QWK in one self-reported result, not reproduced, plus local development figures); no evidence was found for any other.

### Cited Findings

**Photos in general (observational studies)**
- In 468 adopted black Labrador-mix dogs in the US, a subjective overall photo quality rating had the largest impact on time to adoption; eye contact, standing, appropriate size, outdoor location and non-blurry images were also associated with faster adoption; cage, bandana and visible tongue showed no effect. [abstract via Consensus] [Lampe and Witte](https://consensus.app/papers/details/w:4b18c90b-48ea-4fef-8bad-b662aad3376b/?utm_source=claude_code)
- In 8,332 Australian dogs, photo attributes were associated with length of stay, but most effect sizes were small, often below 0.2. Median stay was 17.89 days; kennel photos had shorter stays (11.54 days) and natural settings longer ones (19.57 days), which runs against the usual "outdoor is better" advice. [publisher page] [Nakamura et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7022657/)
- A 2022 study predicting adoption speed from online profiles reports that age, breed, quantity and sterilisation are key factors, and that text features helped only regression and gradient boosting. The abstract reports no image features. [abstract via Consensus] [Zadeh et al.](https://consensus.app/papers/details/w:cef4bfbf-83f2-471e-bc26-e4570d5256eb/?utm_source=claude_code)
- A 2020 paper fused CNN image features and text for PetFinder adoptability and reports that ensembling improved accuracy. The abstract gives no image-only contribution. [abstract via Consensus] [Ye et al.](https://consensus.app/papers/details/w:ae8c9f27-5f3e-494a-a36a-5f35c52cb71c/?utm_source=claude_code)

**Image features on the Adoption Prediction data**
- One public repository reports test QWK rising from 0.3625 (tabular) to 0.3882 with Vision and text features together. The image contribution is not separated. [publisher page, self-reported] [ikeiba/pet-finder](https://github.com/ikeiba/pet-finder)
- Another AI Fur Good entry reports QWK rising from 0.392 to 0.413 when photo scores from its Pawpularity model were added, better in all 5 rescuer-grouped folds. [publisher page, self-reported, not reproduced] [pawboost](https://github.com/kesavanpotti-dharshan/pawboost-petfinder-ai)
- This project's own notes record development AUC of 0.694 for the profile model, 0.712 with photo risk and 0.719 with an optional encoder. [local, unpublished] [compliance review](file:///D:/petfinder-ai-fur-good/docs/KAGGLE_COMPLIANCE_DEC29.md)

**External data tried locally (not images, except the blur set)**
- A Sonoma County tabular transfer scored AUC 0.526 alone on Malaysian listings and did not improve the main model (0.73128 to 0.73091). [local audit] [external data audit](file:///D:/petfinder-ai-fur-good/docs/EXTERNAL_TRANSFER_DEC29.md)
- The CC0 blur set did not transfer well to pet blur labels and was not adopted. It was never tested on adoption speed. [local audit] [alternative datasets note](file:///D:/petfinder-ai-fur-good/docs/ALTERNATIVE_PET_QUALITY_DATASETS_RESEARCH.md)

### Inferences
- Expect a gain of a few hundredths in QWK or AUC from photo features, not a large one.
- Three claims must be kept separate: photos carry some signal (moderate support), Pawpularity-style photo scores help (one self-reported external result plus local development figures), and external datasets help (no support found).
- The observational studies cover dogs, mostly specific breeds, in the US and Australia. They show association, not that changing a photo causes faster adoption.

### Gaps
- The Adoption Prediction winning solution and any official image ablation were not retrieved. A search summary of a blog puts the winning QWK at 0.453 [snippet only] ([blog](https://francescopochetti.com/petfinder-a-blend-of-machine-and-deep-learning-approaches-catboost-and-mxnet-in-sagemaker-studio/)).
- No study was found measuring days-to-adoption gains from pretraining on any external pet image dataset.
- The Adoption Prediction label is a speed class, not an exact day count.

## What is the licence status of weights pretrained on ImageNet, for entries requiring open-source licensing?

### Takeaway
It is unsettled: ImageNet's terms restrict the images to non-commercial research, and both timm and torchvision tell users to judge for themselves whether that carries into the weights. The competition's winner licence has an explicit carve-out for incompatibly licensed pretrained models, but the organiser FAQ (as paraphrased in local notes) separately bars non-commercial data and models, so only the host can settle it.

### Cited Findings

**Competition rules**
- Winners license code under an OSI-approved licence that does not limit commercial use. Verbatim: "In the event that input data or pretrained models with an incompatible license are used to generate your winning solution, you do not need to grant an open source license in the preceding sentence for that data and/or model(s)." (Rule B.5.a) [local copy of rules] [rules text](file:///D:/petfinder-ai-fur-good/Kaggle/competition_rules_full.txt)
- External data must be publicly available and equally accessible at no cost, or meet the Reasonableness Standard; external models are acceptable unless the host prohibits them (B.6). [local copy of rules] [rules text](file:///D:/petfinder-ai-fur-good/Kaggle/competition_rules_full.txt)
- Competition Data may be used for non-commercial purposes only, including the competition, and for academic research and education (B.4.a). [local copy of rules] [rules text](file:///D:/petfinder-ai-fur-good/Kaggle/competition_rules_full.txt)
- Organiser FAQ 772118, as paraphrased locally: credit PetFinder.my; no non-commercial data or pretrained models. A fetch of the original page was attempted and returned only the page title. [local paraphrase] [HANDOFF_NEXT.md](file:///D:/petfinder-ai-fur-good/HANDOFF_NEXT.md), [FAQ link](https://www.kaggle.com/competitions/petfinder-ai-fur-good/discussion/772118)

**Publisher statements on ImageNet**
- ImageNet terms: the researcher shall use the database only for non-commercial research and educational purposes, and ImageNet does not own the image copyrights. [snippet only; image-net.org timed out] [access agreement](https://image-net.org/accessagreement), [about](https://image-net.org/about)
- timm: code is Apache 2.0; "ImageNet was released for non-commercial research purposes only"; "It's not clear what the implications of that are for the use of pretrained weights from that dataset"; assume the dataset licence applies to models the author trained, and seek legal advice for commercial products. [publisher page] [timm README](https://github.com/huggingface/pytorch-image-models)
- torchvision: pretrained models "may have their own licenses or terms and conditions" derived from the training dataset, and it is the user's responsibility to determine permission. SWAG weights are CC BY-NC 4.0. [publisher page] [torchvision README](https://github.com/pytorch/vision)

**Vision models**

| Model | Size | Code licence | Weights licence | Training data | Verdict for a browser entry | Tag and source |
|---|---|---|---|---|---|---|
| PE-Core T16 / S16 (384 px) | Vision tower about 0.01B (T16), 0.02B (S16); text 0.04B | Apache-2.0 | Apache-2.0 | Paper describes 5.4B public image alt-text pairs for PE Core and does not list ImageNet, but details B, L, G only. The PE README does not say how T16 and S16 were trained or whether they were distilled | Most promising non-ImageNet option; confirm T/S training data | [publisher page] [repo](https://github.com/facebookresearch/perception_models), [PE README](https://github.com/facebookresearch/perception_models/blob/main/apps/pe/README.md), [card](https://huggingface.co/timm/PE-Core-T-16-384), [paper](https://arxiv.org/html/2504.13181) |
| TinyCLIP ViT-8M/16 | About 8M vision parameters (from name) | MIT | `mit` tag on `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` | YFCC-15M (LAION for most larger variants) | Small, MIT-tagged, not ImageNet-pretrained; underlying image rights unclear | [publisher page] [repo](https://github.com/wkcn/TinyCLIP), [LICENSE](https://github.com/wkcn/TinyCLIP/blob/main/LICENSE), [model record](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M) |
| DINOv2-small | 22.1M parameters | Apache-2.0 | Apache-2.0 | LVD-142M, whose seeds include ImageNet | Usable under its licence; carries the same upstream question | [API/card] [card](https://huggingface.co/facebook/dinov2-small); [local audit] [paper](https://arxiv.org/html/2304.07193) |
| SigLIP2 base | 375M parameters (both towers) | Apache-2.0 | Apache-2.0 | Web image-text data, not re-checked | Too large for browser; suitable as offline teacher | [API/card] [card](https://huggingface.co/google/siglip2-base-patch16-224) |
| MobileNetV4-Conv-Small | 3.8M parameters | Apache-2.0 | Apache-2.0 card tag, which conflicts with the timm README advice to assume the ImageNet dataset licence applies to weights its author trained | ImageNet-1k | Unclear (ImageNet); not a cleaner replacement for MobileNetV3 | [API/card] [card](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k) |
| torchvision MobileNetV3-Large (currently shipped base) | Not re-checked | BSD-3-Clause | No separate licence found | ImageNet-1K | Unclear (ImageNet) | [local audit] [rules note](file:///D:/petfinder-ai-fur-good/docs/RULES_VERIFIED.md) |
| DINOv3 | Not checked | DINOv3 License | Custom "DINOv3 License": royalty-free, use restrictions, indemnity, licence text must travel with redistribution | Not checked | Not an OSI licence; avoid | [publisher page] [LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| MobileCLIP / MobileCLIP-S1 | Not checked | MIT | Apple research-only terms ("exclusively for Research Purposes", non-commercial) | Data under CC BY-NC-ND 4.0 | Excluded | [publisher page] [repo](https://github.com/apple/ml-mobileclip), [model licence](https://huggingface.co/apple/MobileCLIP-S1/blob/main/LICENSE), [data licence](https://github.com/apple/ml-mobileclip/blob/main/LICENSE_DATA) |

**Multilingual text models (English, Malay, Chinese)**

| Model | Size | Licence (card) | Malay / Chinese | Verdict | Tag and source |
|---|---|---|---|---|---|
| multilingual-e5-small | Quantised ONNX (int8) 118 MB; fp16 235 MB | MIT | `ms`, `zh`, `en` all tagged | Best language coverage; permissive weights licence, but fine-tuned partly on MS MARCO, which is "intended for non-commercial research purposes only" (same upstream question as ImageNet). 118 MB is heavy for a page load | [API/card] [card](https://huggingface.co/intfloat/multilingual-e5-small), [ONNX files](https://huggingface.co/Xenova/multilingual-e5-small/tree/main/onnx), [E5 paper](https://arxiv.org/html/2402.05672), [MS MARCO terms](https://microsoft.github.io/msmarco/) |
| paraphrase-multilingual-MiniLM-L12-v2 | Quantised ONNX 118 MB; 384-dim | Apache-2.0 | `ms` listed; Chinese appears as `zh-cn`, `zh-tw` | Alternative on licence; training data not verified, so upstream terms are unknown | [API/card] [card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), [ONNX files](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/tree/main/onnx) |
| granite-embedding-107m-multilingual | About 107M (from name) | Apache-2.0 | Chinese yes, Malay not listed | Excluded for Malay | [API/card] [card](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) |
| EmbeddingGemma-300m | 0.3B parameters; Q4 and Q8 checkpoints | Gemma Terms of Use (prohibited-use policy; gated; terms dated 1 April 2026) | "100+ spoken languages"; Malay not named on page read | Not an OSI licence; avoid | [publisher page] [card](https://huggingface.co/google/embeddinggemma-300m), [terms](https://gemma.ai/resources/terms/) |
| Mesolitica Malaysian embeddings | 64M to 600M variants | Not seen | Malay-focused | Unverified | [snippet only] [report](https://arxiv.org/pdf/2402.03053), [repo](https://huggingface.co/mesolitica/embedding-malaysian-mistral-64M-32k/tree/main) |

### Inferences
- "Permissive weight licence" and "clean training data" are different tests. Most web-scale models (PE Core, TinyCLIP, SigLIP2, e5) pass the first and cannot be fully checked on the second.
- Removing ImageNet starting weights would not fully remove ImageNet exposure if DINOv2 stays as a teacher.
- The B.5.a carve-out concerns what a winner must open-source. It does not by itself show that a non-commercial input is allowed to be used, which is what the FAQ addresses.
- The lowest-risk route is to ask the host whether the FAQ rule covers weight licences, training data or both, and in parallel to test a PE-Core-T16 or TinyCLIP starting point. A draft question already exists in [RULES_VERIFIED.md](file:///D:/petfinder-ai-fur-good/docs/RULES_VERIFIED.md).

### Gaps
- No host ruling on ImageNet-pretrained weights was found. Local notes record the question as open.
- The full ImageNet agreement was not fetched from the publisher.
- Browser (ONNX, transformers.js) compatibility, download size and accuracy of PE-Core-T16 and TinyCLIP were not tested or verified.
- Training data of paraphrase-multilingual-MiniLM and granite was not verified.
- EfficientNet-Lite and MobileCLIP2 licences were not checked separately.
