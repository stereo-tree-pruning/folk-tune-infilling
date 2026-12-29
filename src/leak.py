"""Leak audit: for every analysed reference tune, the largest share of its interval 6-grams found in ONE tune that its network was trained on. usage: leak.py
Written to results/leak.npy (one value per entry of chg.pkl); choice.py uses it for the subset 'far'."""
import os, glob, pickle, collections, numpy as np; from exp import W, PK
n = 6; X = pickle.load(open(PK, 'rb')); NF = collections.Counter(o['fam'] for o in X if o['fam']); L = np.load(os.path.join(W, 'links.npy')); C = pickle.load(open(os.path.join(W, 'chg.pkl'), 'rb')); key = np.array([NF.get(o['fam'], 0) >= 4 for o in X]); fold = np.array([o['fold'] for o in X]); bad = collections.defaultdict(set)
for a, b in np.r_[L, L[:, ::-1]].tolist():
    if key[a]: bad[fold[a]].add(b)
g = lambda x: {np.diff(x)[i:i + n].astype(np.int8).tobytes() for i in range(len(x) - n)}; I = collections.defaultdict(list); [I[z].append(k) for k, o in enumerate(X) for z in g(o['x'])]; out = np.full(len(C), np.nan); who = {}; memo = {}
for i, o in enumerate(C):
    m = (o['frame'], o['x'].tobytes())
    if m not in memo:
        s = g(o['x']); c = collections.Counter(); [c.update(I[z]) for z in s]; f = o['fold']; best = max(((v, k) for k, v in c.items() if fold[k] != f and k not in bad[f]), default=(0, -1)); memo[m] = best[0] / max(1, len(s)), best[1]
    out[i], who[i] = memo[m]
np.save(os.path.join(W, 'leak.npy'), out); print('analysed tunes', len(C), 'share of 6-grams in the closest training tune: quantiles .5 .75 .9 .95 1', np.nanquantile(out, [.5, .75, .9, .95, 1]).round(2)); R = {}; [R.update(pickle.load(open(q, 'rb'))) for q in glob.glob(os.path.join(W, 'ref_[0-9].pkl'))]
if R:
    k = np.array(sorted(R)); ms = np.array([R[i][0].mean() for i in k]); lo = out[k]
    for a, b in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)): q = (lo >= a) & (lo < b); print(f'overlap {a}-{b}: {q.sum()} tunes, mean s', ms[q].mean().round(3) if q.any() else '-')
    for i in k[np.argsort(-lo)][:200:40]: print(C[i]['fam'], C[i]['frame'], 'overlap', out[i].round(2), '->', X[who[i]]['id'], X[who[i]]['fam'] or '(no family)', 'mean s', R[i][0].mean().round(2))
