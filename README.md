# Job-Candidate Matching Engine (NLP Practical Assessment)

Given a job description (JD), the pipeline ranks candidate CVs, explains each candidate's score
(semantic similarity, matched/missing skills, neural-network shortlist probability), and classifies
short candidate feedback as positive or negative.

Methods: TF-IDF and self-trained word2vec (gensim), string-similarity skill matching
(Levenshtein + character-trigram Jaccard), score fusion, a linear SVM written from scratch in numpy,
a feed-forward neural network in PyTorch. No pre-trained transformer or LLM embeddings are used.

## 1. Setup (clean machine)

```bash
conda create -n jobmatch python=3.11 -y
conda activate jobmatch
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ipykernel install --user --name jobmatch
```

The NLTK data (stopwords, WordNet) is downloaded automatically by `01_data_prep.ipynb`.
In VS Code / Jupyter, select the kernel **jobmatch**.

## 2. Data

| File                                | Source                                                                                                                                              |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/raw/raw_resume.csv`           | Kaggle, avishekmajhi/resume-dataset (renamed). 8,234 CVs, 10 tech job categories. Download it yourself and place it here.                           |
| `data/raw/jds/*.txt`                | 8 job descriptions collected from US LinkedIn job posts (Dec 2026). Company names, benefits, salary and legal text removed. File name = job family. |
| `data/raw/skill_pairs_labelled.csv` | 122 hand-labelled skill pairs for evaluating the skill matcher (C3)                                                                                 |
| `data/raw/feedback.csv`             | 400 AI-generated feedback / recruiter-note texts (C7). Re-create with `python make_feedback.py`                                                     |

**Ethics:** emails, URLs and phone numbers in the CVs are masked in `01_data_prep.ipynb`.
Only the first 4 words of a CV (its job title) are ever printed.

## 3. Run order

Run the notebooks top to bottom, in this order. Each one saves its outputs to `data/processed/` or `models/`,
and the next one loads them.

| Step | Notebook / script         | Component                                                                       | Runtime (approx.) |
| ---- | ------------------------- | ------------------------------------------------------------------------------- | ----------------- |
| 1    | `01_data_prep.ipynb`      | C1: cleaning, anonymising, sections, labelled pairs, split by candidate         | < 1 min           |
| 2    | `02_representation.ipynb` | C2: TF-IDF, 8 word2vec models, pooling comparison, OOV                          | 10 to 15 min      |
| 3    | `03_skill_matching.ipynb` | C3: skill lexicon, string similarity, precision/recall, skill scores            | < 1 min           |
| 4    | `04_ranking.ipynb`        | C4: fusion, P@10, R@10, MAP, NDCG@10, MRR, error analysis                       | < 1 min           |
| 5    | `05_svm.ipynb`            | C5: linear SVM from scratch, tuning, loss curves, LinearSVC benchmark, L1 vs L2 | ~2 min            |
| 6    | `06_neural_network.ipynb` | C6: neural network, gradient check, SVM vs NN, scaling, learning curves         | ~1 min            |
| 7    | `07_sentiment.ipynb`      | C7: sentiment with SVM and NN on TF-IDF and word2vec                            | < 1 min           |
| 8    | `rank.py`                 | C8: demo (see below)                                                            | < 1 min           |

## 4. Demo (C8)

```bash
python rank.py --jd data/raw/jds/Python_Developer.txt
python rank.py --jd any_new_job.txt --top 20 --out shortlist.csv
```

Output per candidate: `fused` score (ranking), `semantic` (word2vec cosine), `skill` (share of the JD's
skills the CV has), `nn_prob` (neural-network shortlist probability), plus matched and missing skills.

## 5. Reproducibility (seeds)

- `SEED = 42` everywhere: `random`, `numpy`, `torch.manual_seed`, all `train_test_split` / `sample` calls.
- word2vec: `seed=42`, `workers=1` and a fixed md5-based hash function (`utils.stable_hash`),
  because multi-threading and Python's built-in `hash()` would otherwise change the vectors on every run.
- PyTorch: `torch.use_deterministic_algorithms(True)` and a seeded data-shuffling generator.
- Package versions are pinned in `requirements.txt`. The same code + seeds + versions give the same numbers.

## 6. Project structure

```
job_matching/
├── 01_data_prep.ipynb          # C1: cleaning, sections, split, pairs
├── 02_representation.ipynb     # C2: TF-IDF vs word2vec
├── 03_skill_matching.ipynb     # C3: lexicon + fuzzy skill matching
├── 04_ranking.ipynb            # C4: fusion and ranking metrics
├── 05_svm.ipynb                # C5: linear SVM from scratch
├── 06_neural_network.ipynb     # C6: neural network vs SVM
├── 07_sentiment.ipynb          # C7: feedback sentiment
├── rank.py                     # C8: demo, ranks all CVs for a JD
├── utils.py                    # shared helpers (cleaning, metrics)
├── skills_lexicon.py           # 72 skills + "implies" rules
├── skill_matcher.py            # C3 matcher packaged for rank.py
├── make_feedback.py            # generates the C7 texts (seed 42)
├── decision_log.md             # dated log of decisions and changes
├── requirements.txt            # pinned package versions
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── raw_resume.csv      # download from Kaggle (not in repo)
│   │   ├── jds/                # 8 job descriptions (.txt)
│   │   ├── skill_pairs_labelled.csv
│   │   └── feedback.csv
│   └── processed/              # created by the notebooks
└── models/                     # created by the notebooks
```
