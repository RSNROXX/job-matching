"""Skill matching from 03_skill_matching.ipynb, packaged so rank.py can use it on a NEW job description."""
import re
from nltk.corpus import wordnet
from utils import clean_tokens
from skills_lexicon import SKILLS, IMPLIES

alias_to_skill = {}
for _skill, _aliases in SKILLS.items():
    for _a in _aliases:
        alias_to_skill[' '.join(clean_tokens(_a))] = _skill
single_aliases = [a for a in alias_to_skill if ' ' not in a]
multi_aliases = {a: s for a, s in alias_to_skill.items() if ' ' in a}


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lev_ratio(a, b):
    return 1 - levenshtein(a, b) / max(len(a), len(b))


def char_ngrams(s, n=3):
    s = f' {s} '
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard(a, b):
    A, B = char_ngrams(a), char_ngrams(b)
    return len(A & B) / len(A | B)


def strip_version(t):
    if not re.search(r'\d', t):
        return t
    s = re.sub(r'(\d+(\.\d+)*[a-z]?|\.x|\.\w{1,3})$', '', t)
    return s if len(s) >= 3 else t


def skill_of(term, lev_t, jac_t):
    n = ' '.join(clean_tokens(term))
    if n in alias_to_skill:
        return alias_to_skill[n]
    if ' ' in n or len(n) < 4:
        return None
    if strip_version(n) in alias_to_skill:
        return alias_to_skill[strip_version(n)]
    if wordnet.synsets(n):
        return None
    best, best_score = None, 0
    for a in single_aliases:
        if len(a) < 4 or abs(len(a) - len(n)) > 2 or a[0] != n[0]:
            continue
        l, j = lev_ratio(n, a), jaccard(n, a)
        if (l >= lev_t or j >= jac_t) and l + j > best_score:
            best, best_score = alias_to_skill[a], l + j
    return best


def extract_skills(tokens, lev_t, jac_t):
    found = {s for s in (skill_of(t, lev_t, jac_t) for t in set(tokens)) if s}
    for n in (2, 3):
        for i in range(len(tokens) - n + 1):
            gram = ' '.join(tokens[i:i + n])
            if gram in multi_aliases:
                found.add(multi_aliases[gram])
    for s in list(found):
        found.update(IMPLIES.get(s, []))
    return found
