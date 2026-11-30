# Mining Patient Experiences from Drug Reviews

[![tests](https://github.com/rauulsaiz/drug-review-mining/actions/workflows/tests.yml/badge.svg)](https://github.com/rauulsaiz/drug-review-mining/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Can what patients write about a drug reveal what kind of drug it is?**

Official drug classes (ATC) describe what a drug *is*. Online reviews describe how it *feels*. This project turns 215,063 free-text reviews from Drugs.com into structured patient experiences, and tests whether the two agree for four conditions: birth control, depression, pain and acne.

**Main finding: they do.** In all four conditions, drugs of the same class have significantly more similar side-effect profiles than drugs of different classes (permutation tests, q ≤ 0.006), using only what patients wrote.

![Drugs ordered by the side effects patients report](results/06_validation/figures/drug_similarity_highlight.png)

*Drugs ordered by hierarchical clustering of the side effects their patients report. Dots mark pairs of the same official class: they gather in the red blocks, although the ordering never sees the classes.*

| | |
|---|---|
| **Data** | 215,063 reviews → 128,663 after cleaning → 36,365 in the four conditions |
| **Techniques** | NLP, locality-sensitive hashing, clustering, frequent itemsets, Sentence-BERT, hypothesis testing with FDR control |
| **From scratch** | MinHash + LSH, A-priori, PCY, k-means++, Davies-Bouldin, c-TF-IDF, rule-based side-effect extractor |
| **Stack** | Python, pandas, NumPy, SciPy, scikit-learn, Sentence-Transformers, pytest, GitHub Actions |

## Key results

**1. Drugs of the same class feel alike.** Permutation test with 10,000 shuffles, on the side-effect profiles at ATC level 4:

| Condition | Drugs | Same-class similarity gap | q-value | Most similar drug is in the same class (chance) |
|---|---|---|---|---|
| Birth control | 15 | +0.60 | < 0.001 | 93 % (41 %) |
| Depression | 24 | +0.14 | 0.006 | 53 % (29 %) |
| Pain | 27 | +0.33 | 0.001 | 44 % (7 %) |
| Acne | 15 | +0.92 | < 0.001 | 55 % (14 %) |

The exceptions are plausible too: mirtazapine and quetiapine belong to different classes, but patients describe both through weight gain and drowsiness.

**2. Some side-effect combinations belong to one medicine.** Of 127 side-effect pairs associated within a condition, 98 are reported significantly more often with one drug than with its alternatives (Fisher's exact test, 5 % FDR).

<img src="results/04_side_effects/figures/drug_specific_pairs.png" alt="Drug-specific side-effect pairs" width="520">

**3. What patients experienced adds to knowing which drug they took when predicting the rating.** ROC AUC for high (≥ 7) vs low (≤ 4) ratings, 5-fold cross-validation:

| Features | Birth control | Depression | Pain | Acne |
|---|---|---|---|---|
| Drug only | 0.58 | 0.62 | 0.71 | 0.66 |
| Experience type (cluster) | 0.71 | 0.67 | 0.71 | 0.68 |
| Drug + experience type + side effects | **0.81** | **0.75** | **0.79** | **0.74** |

**4. PCY does not beat A-priori here.** Its bitmap removes 80-98 % of the candidate pairs, but with only 57 items A-priori needs at most 3 KB for its second pass, and PCY is slower.

## How it works

| Notebook | What it does | Methods |
|---|---|---|
| [01 Cleaning and LSH](notebooks/01_cleaning_lsh.ipynb) | Cleans 215k reviews down to 128,663 and removes duplicates and near-duplicates | Shingling, MinHash + LSH |
| [02 ATC mapping](notebooks/02_atc_mapping.ipynb) | Maps more than 3,600 brand and generic names to pharmacological classes | RxNorm API (cached) |
| [03 Clustering](notebooks/03_clustering.ipynb) | Groups the 36,365 reviews of four conditions into 100 clusters | TF-IDF, LSA, k-means(++), DBSCAN, Davies-Bouldin |
| [04 Side effects](notebooks/04_side_effects.ipynb) | Extracts side effects from free text and mines the combinations | Regex lexicon with negation rules, A-priori, PCY, association rules |
| [05 Embeddings](notebooks/05_embeddings.ipynb) | Describes the clusters and compares them with clustering by meaning | Sentence-BERT (BioLORD-2023), c-TF-IDF, KeyBERT-style ranking |
| [06 Validation](notebooks/06_validation.ipynb) | Compares drug profiles with the ATC classes and predicts ratings | Hierarchical clustering, permutation tests, logistic regression |
| [07 Similar stories](notebooks/07_similar_stories.ipynb) | Finds patients who tell the same story about different drugs | MinHash on words, random-hyperplane LSH on embeddings, permutation tests |

```mermaid
flowchart LR
    raw[(UCI reviews)] --> n1[01 Cleaning + LSH]
    n1 --> n2[02 ATC mapping]
    n1 --> n3[03 Clustering]
    n1 --> n4[04 Side effects]
    n1 --> n5[05 Embeddings]
    n3 --> n5
    n2 --> n6[06 Validation]
    n3 --> n6
    n4 --> n6
    n5 -. cluster labels .-> n6
    n2 --> n7[07 Similar stories]
    n1 --> n7
    n5 --> n7
```

## Code

The notebooks tell the story; the reusable algorithms live in [`src/patient_mining`](src/patient_mining):

| Module | Content |
|---|---|
| [`minhash_lsh`](src/patient_mining/minhash_lsh.py) | Shingling, MinHash, banding, random-hyperplane LSH |
| [`apriori`](src/patient_mining/apriori.py), [`pcy`](src/patient_mining/pcy.py), [`association_rules`](src/patient_mining/association_rules.py) | Frequent itemsets and rules |
| [`side_effects`](src/patient_mining/side_effects.py) | Side-effect extractor: 57 concepts, 450 patient phrasings |
| [`clustering`](src/patient_mining/clustering.py), [`topics`](src/patient_mining/topics.py) | k-means++, Davies-Bouldin, c-TF-IDF, NPMI |
| [`drug_similarity`](src/patient_mining/drug_similarity.py), [`stats`](src/patient_mining/stats.py), [`text_cleaning`](src/patient_mining/text_cleaning.py), [`drug_families`](src/patient_mining/drug_families.py) | Profile comparison, FDR correction, text cleaning, brand ↔ generic families |

```python
>>> from patient_mining.side_effects import review_basket
>>> review_basket("I didn't get nausea, but it gave me headaches.", condition='Birth Control')
['headache']
```

The tests check, among others, that A-priori, PCY and brute force return identical itemsets, and that the Davies-Bouldin index matches scikit-learn.

## Run it

```bash
pip install -r requirements.txt
pytest
```

To rerun the analysis, download the [UCI Drug Review dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip), unzip the two `.tsv` files into `data/raw/`, and run:

```bash
python run_pipeline.py
```

This runs notebooks 01, 02, 04 and 06. Notebooks 05 and 07 also need the Sentence-BERT embeddings in `data/embeddings/`. They are too large for the repository (395 MB): notebook 05 has the code to compute them (a GPU is recommended), or open an issue and I will share them. The results are committed in [`results`](results), so everything can be read without running it.

## Limitations

- **Side-effect extraction:** precision 0.74 and recall 0.67 on 80 blind reviews. The gold labels were annotated by an LLM, so these numbers are indicative.
- **Clusters:** some follow drug names rather than experiences. Sentence-BERT groups by drug even more, unless drug names are masked.
- **Self-selection:** reviews over-represent strong experiences. Profiles describe what reviewers report, not true side-effect rates.
- **Not medical advice:** all associations are observational.

## Data

Gräßer, Kallumadi, Malberg & Zaunseder (2018). *Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning*. Digital Health 2018. The reviews are not covered by the license of this code.

Developed for *Computational Tools for Data Science*, Technical University of Denmark (DTU), 2026.
