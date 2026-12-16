# Decision Log: Job-Candidate Matching Engine

Working log of what I decided, what I tried, what failed and what I changed. Newest entries at the bottom.

---

## 2026-12-14 (Mon)

### Planning
- Read all course material (lecture slides + notebooks) and the assessment PDF. Turned the PDF into a checklist so no requirement gets lost.
- Noticed that my course notebook on document ranking uses sentence-transformers, which the assessment does not allow. Decided not to reuse that part.

### Environment
- **Decision:** new conda env `jobmatch` with Python 3.11 and pinned versions in `requirements.txt`.
- **Why:** my old env (Python 3.13) had install problems before, and gensim 4.3.3 needs numpy < 2 and scipy < 1.14. Pinning versions makes the results reproducible on a clean machine.
- Installed CPU-only PyTorch (the GPU version is ~2 GB and not needed).

### Dataset choice (tried 5 options)
| Option | Result | Why |
|---|---|---|
| Bhawal "Resume Dataset" (2,484 CVs, 24 categories) | Rejected | Clean and anonymised, but only 40 CVs mention Python, too few for word2vec checks and skill matching |
| `resume_data.csv` (9,544 rows) | Rejected | Only ~168 unique CVs (below the 300 minimum), no job family per CV, links and addresses inside |
| Synthetic `Resume_Data.csv` (123k rows) | Rejected | Median 30 words per "CV", perfectly balanced classes, no sections: generated keyword lists, not real CVs |
| ResumeAtlas (13,389 CVs, 43 classes) | Not used | Built from Kaggle + Indeed sources, so it likely contains the same CVs as my other options, plus all their duplicate and privacy problems |
| **avishekmajhi/resume-dataset (8,234 CVs, 10 tech categories)** | **Chosen** | Real CVs (~800 words median), rich in tech skills (2,259 mention Python) |

- **Trade-off:** this dataset is not anonymised (199 emails, 198 phone numbers), so I mask them in C1. Its categories overlap more, so labels are noisier.
- Renamed the file to `raw_resume.csv`. Source: https://www.kaggle.com/datasets/avishekmajhi/resume-dataset
- License: **MIT**. Kaggle description: a tech-only resume dataset for resume classification, made by the uploader "by augmenting and merging some existing datasets". Columns: `Resume` (text) and `Category` (the job the resume was used to apply for).
- **Risk noted:** "augmenting" can mean near-copies of the same CV with small changes. I removed exact duplicates, but near-duplicates could still land in both train and test and make my results a bit optimistic. I name this as a limitation in the report.

### Job families
- **Decision:** 8 JDs: Python_Developer, Java_Developer, Web_Developer, Database_Administrator, Security_Analyst, Systems_Administrator, Network_Administrator, Project_manager.
- **Why not all 10:** Front_End_Developer is almost the same job as Web_Developer, and Software_Developer overlaps with Python, Java and Web at once. Giving them their own JD would mostly add label noise. Dropping them **reduces** label noise, it does not remove it: Systems vs Network Administrator and Python vs Web Developer still overlap.
- Their CVs stay in the corpus as hard "not shortlist" candidates.

### Job descriptions
- Collected 8 JDs from LinkedIn job posts (US market).
- **Tried, failed, changed:**
  - Started with German posts (Hamburg). Rejected: my CVs are English US CVs, so German words never match, and translating them would add a translation bias and a market mismatch (German degree types, German language requirements). Switched to US posts so CVs and JDs come from the same market.
  - Rejected 2 generic template posts from a large consulting firm: no concrete skills or tools, and no clear job family.
  - Rejected 1 "Python" post that was really an AI data-labelling job (rubrics, preference data), which none of my CVs could match.
- Cleaning: removed company names, benefits, salary, legal/EEO text and duplicated requirement lists (duplicates would be double counted by TF-IDF). Trimmed long posts by **cutting only, never adding text**, to stay within 200 to 400 words.
- Mapped a post titled "Network Engineer" to the Network_Administrator family (same duties: switches, firewalls, CCNA).

---

## 2026-12-15 (Tue)

### C1 data preparation
- Removed 67 duplicate CVs (same CV in train and test = leakage) and 43 CVs with fewer than 50 words. Left: **8,124 CVs**.
- Masked emails, URLs and phone numbers with placeholder tokens. Emails/phones went from (199, 205) to (0, 0).
- Split each CV into sections (summary, experience, education, skills, other) by finding the section titles. Limitation: a title word used inside a sentence (e.g. "Education Department") can be mistaken for a title.
- Tokeniser keeps `+`, `#` and `.` inside words so `c++`, `c#` and `node.js` survive.
- **Tried, failed, changed:** first version used `strip('.')`, which turned `.net` into `net` (colliding with "network"). Changed to `rstrip('.')` so only trailing dots are removed.
- Lemmatiser treats every word as a noun, so "developed" stays "developed". Accepted as a limitation (a POS tagger would be slower and more complex).
- Vocabulary size: **66,598**

### C1 labels and split
- Label for a (JD, CV) pair = 1 if the CV's category equals the JD's family, otherwise 0. **64,992 pairs, ~11% positive.**
- Split 70/15/15 **by candidate** (not by pair), stratified by category, seed 42. Reason: every CV appears in 8 pairs; splitting by pair would put the same person in train and test.
- Labelling limitations: a category is not a skill level (a junior Python CV counts as a match for a senior JD), overlapping roles count as wrong, and the category is the job applied for, not necessarily the best fit.

### C2 representation
- TF-IDF baseline fitted on train CVs only (min_df=3, max_df=0.9, sublinear tf).
- Trained 8 word2vec models on train CVs: CBOW and skip-gram, dimensions 100 and 200, windows 5 and 10.
- Reproducibility: `workers=1` and my own md5-based hash function, because Python's built-in `hash()` changes every time Python starts.
- **Result (val, MAP):** best = **SG_d200_w10 + mean pooling, 0.554** vs TF-IDF 0.516.
- Skip-gram beat CBOW, probably because skill words are rare words and skip-gram learns rare words better.
- **Tried, didn't work:** TF-IDF-weighted pooling was **worse** than plain mean for every model. Likely reason: IDF boosts rare tokens, and many rare tokens are typos or names.
- OOV words in the JDs are all newer technologies (`fastapi`, `next.js`, `tailwind`, `m365`, `entra`): the CVs are a few years older than the 2026 JDs.
- Nearest neighbours of "java" were noisy (`xst`, `django1.0`, `htmtl`), a warning sign for the Java JD.

### C3 skill matching
- Hand-made skill lexicon: 72 skills with aliases, plus a one-way "implies" list (MySQL implies SQL, not the other way round).
- Pipeline per word: exact alias, then version strip (`django1.7` to `django`), then fuzzy match with Levenshtein **or** Jaccard on character 3-grams.
- 122 labelled skill pairs (52 constructed, 70 sampled from my CV vocabulary). Thresholds tuned on a dev half, precision/recall reported on the test half. Selection rule: best recall with dev precision >= 0.95, because a wrong skill match gives a candidate credit they don't deserve.
- **Tried, failed, changed:** the first version matched normal English words to skills in the JDs: `sprint` to Spring, `routine` to routing, `next` to Next.js. Added a dictionary guard: only words that are **not** in WordNet get fuzzy-matched.
- Results on test pairs: Levenshtein only P 0.90 / R 0.30, Jaccard only P 0.88 / R 0.50, **full pipeline P 0.93 / R 0.87**. On all 122 pairs: P 0.95 / R 0.84.
- Failure cases: `iso9000`/`iso20000` matched to ISO 27001 (similar spelling, different standard), `pyhton` missed (a swap counts as 2 edits), glued words like `javascriptfor` missed.
- Reviewed all 122 labels in skill_pairs_labelled.csv on 15.12 before running C3; changed none.

### C4 ranking
- Fusion: min-max normalise both scores per JD, then fused = alpha x semantic + (1 - alpha) x skill. Chose a weighted sum because it is simple and easy to explain to a recruiter. **Alpha = 0.9**, chosen on val by MAP.
- Test results (MAP): TF-IDF only 0.496, word2vec only 0.527, skill only 0.407, TF-IDF + skill 0.500, **word2vec + skill 0.562** (P@10 0.762, NDCG@10 0.786, MRR 0.917).
- Error analysis, Web_Developer JD: 7 of the top-10 mistakes were Front_End_Developer CVs, the category I excluded for overlapping with Web. This confirms the label-overlap decision from 2026-12-14: a recruiter would shortlist these CVs.
- Error analysis, Java_Developer JD (5/10 correct): mistakes were mostly Python Developer CVs, pushed up by the semantic score. The JD mentions "Java" only once and has only 4 skills, so the skill score ties for many CVs.
- Ethics: the error-analysis table shows only the first 4 words of a CV (its title), because longer snippets contained employer names and cities.

### C5 SVM from scratch
- Linear SVM, hinge loss + L2, mini-batch subgradient descent in numpy. Features: element-wise product of JD and CV embeddings (200) + cosine word2vec + cosine TF-IDF + skill score + number of CV skills = 204.
- Class weights because only 11% of pairs are positive (otherwise "always no" gives 89% accuracy). Reported macro-F1.
- Tuned on val: best lr 0.1, lambda 0.0001, 10 epochs (val macro-F1 0.823).
- Test: **our SVM macro-F1 0.811 vs sklearn LinearSVC 0.819** (accuracy 0.903 vs 0.909). The small gap comes from noisy mini-batch steps with a fixed learning rate.
- Loss curves: lr = 1.0 jumps around, lr = 1e-5 barely moves, lambda = 0.1 shrinks the weights and lowers F1 (underfitting).
- L1 vs L2: strong L1 set many weights to exactly 0 (feature selection) but lowered F1.
- The weight of `n_cv_skills` was negative: CVs listing a huge number of skills fit no single family well.

### C6 neural network
- 204 inputs, 64 hidden (ReLU), 1 output (sigmoid), BCE loss with pos_weight, Adam, early stopping on val loss. Same features and split as the SVM.
- Checked my hand-derived backprop gradients against PyTorch's autograd: both match.
- Test: SVM accuracy 0.903 / macro-F1 0.811 / 1.2 s; **NN accuracy 0.953 / macro-F1 0.895** / 23.4 s. Best NN epoch 13 of 30.
- Learning curves: SVM train and val F1 stay close (~0.80), so it **underfits** but does not overfit. NN reaches **0.913 val F1** with almost no gap to train (0.916), and early stopping keeps overfitting in check.
- Feature scaling: on raw features the SVM collapsed from 0.811 to 0.165 macro-F1, the NN dropped from 0.895 to 0.793. The SVM suffers more, because large features like `n_cv_skills` dominate `w . x`.

---

## 2026-12-16 (Wed)

### C3 evaluation size
- Noticed the C3 precision/recall was reported only on the 61 test pairs, below the required 100. Added a second evaluation on all 122 pairs (it includes the tuning half, so it is slightly optimistic, and I say so).

### C7 sentiment
- Binary task on 400 AI-generated feedback texts (59% positive), split 60/20/20.
- **Tried, failed, changed:** the C1 cleaner removes "not" because it is an NLTK stopword. For sentiment I kept negation words and marked the next 2 words with `NOT_`. Without marking, the SVM got only 25% of the 16 negated test texts right; with marking 94% (macro-F1 0.747 vs 0.895).
- Results (test macro-F1): SVM + TF-IDF 0.895, NN + TF-IDF 0.870, SVM + word2vec 0.699, NN + word2vec 0.662.
- Word2vec fails here: the CV-trained model has no vectors for sentiment words (rude, hated, unfair; 16.2% OOV per text), and mean pooling cannot represent negation. Domain transfer from CVs to feedback does not work.
- First attempt used the sentiment tokens (not lemmatised) for word2vec, so even "skills" was OOV. Changed to the C1 cleaner for the word2vec features so words match the model's vocabulary.

### C8 demo
- `rank.py` ranks all CVs for any JD file and prints semantic score, skill score, NN probability and matched/missing skills.
- **Tried, failed, changed:** loading the saved word2vec model in a new script failed, because the model stores the hash function from the notebook. Moved `stable_hash` into `utils.py` and import it before loading.
- Example: for the Python JD, rank 3 is a Full Stack (Web) Developer with the highest text similarity (0.964), but the NN gives it only 0.35 probability while the Python CVs get about 1.0.
- Removed a PyTorch warning by loading the network with `weights_only=True`.

### Report and repository
- First report draft was 13 pages, then 11. Cut text and moved the C2, C3 and C7 result tables to the appendix (key numbers stay in the text) so sections 1 to 7 fit in 5 pages.
- Added a short interpretation under every output in the notebooks, so each number is explained where it appears.
- Put the code on GitHub (private) in 3 commits and tagged the submission as `v1.0.0`. Generated data, trained models and the raw CV file are kept out with `.gitignore`.
