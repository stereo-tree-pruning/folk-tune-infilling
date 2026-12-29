"""Expected change of log p(tune) under singers who look k = 0, 1, 3 or 6 notes ahead or at the whole tune, at the isolated changes of the corpus and of simulated families. usage: cost_k.py
Same free preference for near pitches and same bootstrap over families as choice.py cost; run once per folder (T5_OUT), prints and writes cost_k.json"""
import os, json, numpy as np, choice as C
from exp import W, A
d = C.data(); s = d['alone']; x = {a: b[s] if a != 'u' else b for a, b in d.items()}; _, f = np.unique(x['fam'], return_inverse=True); m = f.max() + 1; n = len(f); i = np.arange(n); lw = x['q'][:, C.HOR.index(999)]; c0 = lw[i, x['c']]; R = dict(singers=lw[i, x['y']] - c0); near, off = C.design(x, [])
for h in (0, 1, 3, 6, 999): lp = x['q'][:, C.HOR.index(h)]; k, _ = C.logit(near, off + lp, x['y']); e = near @ k + off + lp; P = np.exp(e - e.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); R[str(h)] = (P * lw).sum(1) - c0
W_ = np.random.default_rng(0).multinomial(m, np.ones(m) / m, 1000); D = W_ @ np.bincount(f, minlength=m); S = {k: (W_ @ np.bincount(f, v, m)) / D for k, v in R.items()}; o = {k: [float(v.mean()), *np.quantile(S[k], [.025, .975]).tolist()] for k, v in R.items()}
z = lambda a, b, c: (a - b) / (c - b); o['scale'] = [float(z(R['singers'].mean(), R['999'].mean(), R['0'].mean())), *np.quantile(z(S['singers'], S['999'], S['0']), [.025, .975]).tolist()]; o['scale_k3'] = [float(z(R['singers'].mean(), R['3'].mean(), R['0'].mean())), *np.quantile(z(S['singers'], S['3'], S['0']), [.025, .975]).tolist()]
json.dump(o, open(os.path.join(W, 'cost_k.json'), 'w'), indent=1); print(os.path.basename(W), n, {k: [round(q, 2) for q in v] for k, v in o.items()})
