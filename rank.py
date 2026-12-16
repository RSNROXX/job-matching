"""Rank all candidates for a job description.

Usage:
    python rank.py --jd data/raw/jds/Python_Developer.txt
    python rank.py --jd my_new_job.txt --top 20 --out shortlist.csv

Needs the outputs of notebooks 01 to 06 (data/processed/ and models/).
For each candidate it shows:
    semantic  = cosine similarity of word2vec document vectors (C2)
    skill     = share of the JD's skills that the CV has (C3)
    fused     = alpha * semantic + (1 - alpha) * skill, both min-max scaled (C4)
    nn_prob   = shortlist probability from the neural network (C6)
"""
import argparse, json, pickle, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from utils import clean_tokens, doc_vector, identity, stable_hash   # identity + stable_hash are needed to load the saved models
from skill_matcher import extract_skills

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
OUT, MODELS = 'data/processed/', 'models/'


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def main():
    parser = argparse.ArgumentParser(description='Rank candidates for a job description.')
    parser.add_argument('--jd', required=True, help='path to a .txt file with the job description')
    parser.add_argument('--top', type=int, default=10, help='how many candidates to show')
    parser.add_argument('--out', default=None, help='optional: save the full ranking as CSV')
    args = parser.parse_args()

    # ---------- load everything built by notebooks 01-06 ----------
    cvs = pd.read_pickle(OUT + 'cvs_clean.pkl')
    cv_skills = pd.read_pickle(OUT + 'cv_skills.pkl')['skills_found'].values
    with open(OUT + 'c2_vectors.pkl', 'rb') as f:
        vec = pickle.load(f)
    with open(MODELS + 'tfidf.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    w2v = Word2Vec.load(MODELS + vec['best_name'] + '.model')
    th = json.load(open(OUT + 'c3_thresholds.json'))
    alpha = json.load(open(OUT + 'c4_alpha.json'))['word2vec + skill']

    # ---------- process the new JD exactly like the training JDs ----------
    jd_text = open(args.jd, encoding='utf-8').read()
    jd_tokens = clean_tokens(jd_text)
    idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_)) if vec['best_pooling'] == 'tfidf' else None
    jd_vec, jd_oov = doc_vector(jd_tokens, w2v, idf)
    jd_skills = extract_skills(jd_tokens, th['LEV_T'], th['JAC_T'])

    # ---------- scores ----------
    semantic = cosine_similarity(jd_vec[None, :], vec['cv_w2v'])[0]
    cos_tfidf = cosine_similarity(tfidf.transform([jd_tokens]), vec['X_cv_tfidf'])[0]
    skill = np.array([len(jd_skills & s) / len(jd_skills) if jd_skills else 0.0 for s in cv_skills])
    fused = alpha * minmax(semantic) + (1 - alpha) * minmax(skill)

    # ---------- neural network probability (same 204 features as C5/C6) ----------
    n_cv_skills = np.array([len(s) for s in cv_skills])
    X = np.hstack([jd_vec[None, :] * vec['cv_w2v'], semantic[:, None], cos_tfidf[:, None],
                   skill[:, None], n_cv_skills[:, None]])
    with open(MODELS + 'nn_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
    net.load_state_dict(torch.load(MODELS + 'nn_model.pt', weights_only=True))
    net.eval()
    with torch.no_grad():
        nn_prob = torch.sigmoid(net(torch.tensor(scaler.transform(X), dtype=torch.float32))).numpy().ravel()

    # ---------- ranked shortlist with explanations ----------
    result = pd.DataFrame({
        'cv_id': cvs['cv_id'], 'category': cvs['category'],
        'cv_title': cvs['text'].apply(lambda t: ' '.join(t.split()[:4])),
        'fused': fused, 'semantic': semantic, 'skill': skill, 'nn_prob': nn_prob,
        'matched_skills': [', '.join(sorted(jd_skills & s)) for s in cv_skills],
        'missing_skills': [', '.join(sorted(jd_skills - s)) for s in cv_skills],
    }).sort_values('fused', ascending=False).reset_index(drop=True)
    result.index += 1
    result.index.name = 'rank'

    print(f'JD: {args.jd}  ({len(jd_tokens)} tokens, {jd_oov:.1%} OOV for word2vec)')
    print(f'JD skills ({len(jd_skills)}): {sorted(jd_skills)}')
    print(f'Fusion: fused = {alpha} x semantic + {round(1 - alpha, 2)} x skill (both min-max scaled over all CVs)\n')
    pd.set_option('display.width', 220)
    pd.set_option('display.max_colwidth', 45)
    print(result.head(args.top).round(3).to_string())
    if args.out:
        result.round(4).to_csv(args.out)
        print(f'\nFull ranking saved to {args.out}')


if __name__ == '__main__':
    main()
