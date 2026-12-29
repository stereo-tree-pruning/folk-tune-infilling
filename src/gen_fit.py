"""Machine tunes against human tunes on the same rhythms. usage: gen_fit.py [B]
(1) mean s and v per note; (2) v at equal s: v ~ sampler + s + s^2 + s^3 + rhythm controls, all interacting with nothing, bootstrap over templates; (3) change rate that the singers' law of ret.py predicts;
(4) copying: share of 8-note interval patterns of a tune that occur in a tune the generator was trained on"""
import sys, os, glob, json, pickle, numpy as np; from exp import W, PK; from gen import S; from ret import COLS
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; K = ['human', *S]; O = []; pat = {}
for f in sorted(glob.glob(os.path.join(W, 'gen_[0-9].pkl'))): O += [dict(o, fold=int(f[-5])) for o in pickle.load(open(f, 'rb'))]
X = pickle.load(open(PK, 'rb')); grams = lambda x: {np.diff(x)[i:i + 8].astype(np.int8).tobytes() for i in range(len(x) - 8)}
NF = {}; [NF.__setitem__(o['fam'], NF.get(o['fam'], 0) + 1) for o in X if o['fam']]; LK = np.load(os.path.join(W, 'links.npy'))
def trained(fo):
    """the tunes that exp.py train really uses for this fold: without tunes linked to an analysed one and without the validation tunes and their families"""
    key = [o['fold'] == fo and NF.get(o['fam'], 0) >= 4 for o in X]; bad = {int(q) for l in LK for p, q in (l, l[::-1]) if key[p]}; tr = [o for i, o in enumerate(X) if o['fold'] != fo and i not in bad]; va = tr[::20]; tr = [o for i, o in enumerate(tr) if i % 20]; T = 250; fv = {o['fam'] for o in va if o['fam']}; return [o for o in tr if o['fam'] not in fv]
for fo in {o['fold'] for o in O}: pat[fo] = set().union(*[grams(x['x']) for x in trained(fo)])
co = {c: v[0] for c, v in json.load(open(os.path.join(W, 'ret.json')))['all']['coef'].items()}; rows = []; cp = {k: [] for k in K}; ln = []
def ctrl(o, x): c = o['c']; iv = np.abs(np.diff(x)); n = len(x); return np.c_[np.log2(o['d']), c[:, 1] == 1, np.isin(c[:, 1], (1, 2, 3)), c[:, 2] % 2, c[:, 2] // 2, (x - 14) % 12 == 0, np.r_[0, iv], np.r_[iv, 0], np.arange(n) / n, np.arange(n) == 0].astype(float)
for i, o in enumerate(O):
    for j, k in enumerate(K): x, s, r = o[k]; Z = ctrl(o, x); eta = co['s'] * s + co['v'] * (s - r) + Z @ np.array([co[c] for c in COLS[2:]]); rows.append(np.c_[np.full(len(x), i), np.full(len(x), j), s, s - r, eta, Z[:, :5]]); g = grams(x); cp[k].append(len(g & pat[o['fold']]) / max(1, len(g)))
D = np.concatenate(rows); t, a, s, v, eta = D[:, 0].astype(int), D[:, 1].astype(int), D[:, 2], D[:, 3], D[:, 4]; n = len(O); g = np.random.default_rng(0); out = dict(templates=n, notes=int((a == 0).sum())); ws = g.multinomial(n, np.ones(n) / n, B)
def mean(q): num = np.array([np.bincount(t[a == j], q[a == j], n) for j in range(len(K))]); den = np.bincount(t[a == 0], minlength=n); M = (ws @ num.T) / (ws @ den)[:, None]; return num.sum(1) / den.sum(), M
P = np.c_[np.ones(len(s)), [a == j for j in range(1, len(K))][0], *[(a == j) for j in range(2, len(K))], s, s ** 2, s ** 3, D[:, 5:]].astype(float); G = np.stack([P[t == i].T @ P[t == i] for i in range(n)]); H = np.stack([P[t == i].T @ v[t == i] for i in range(n)]); fit = lambda w: np.linalg.solve(np.tensordot(w, G, 1), w @ H)[1:len(K)]
b0 = fit(np.ones(n)); bb = np.array([fit(w.astype(float)) for w in ws[:min(B, 1000)]]); base = np.log(.055 / .945) - eta[a == 0].mean(); pr = 1 / (1 + np.exp(-(eta + base))); R = {q: mean(z) for q, z in (('s', s), ('v', v), ('change', pr))}
for j, k in enumerate(K):
    r = {q: [float(m[j]), *np.quantile(M[:, j], [.025, .975]).tolist()] for q, (m, M) in R.items()}; r['copied'] = float(np.mean(cp[k]))
    if j: r.update({q + '_minus_human': [float(m[j] - m[0]), *np.quantile(M[:, j] - M[:, 0], [.025, .975]).tolist()] for q, (m, M) in R.items()}); r['v_at_equal_s'] = [float(b0[j - 1]), *np.quantile(bb[:, j - 1], [.025, .975]).tolist()]
    e = np.quantile(s[a == 0], np.linspace(0, 1, 9)); e[-1] = 99; q = np.clip(np.searchsorted(e, s, 'right') - 1, 0, 7); r['curve'] = [[float(s[(a == j) & (q == b)].mean()), float(v[(a == j) & (q == b)].mean()), int(((a == j) & (q == b)).sum())] for b in range(8) if ((a == j) & (q == b)).sum() > 20]; out[k] = r; print(k, {q: np.round(z, 3).tolist() if isinstance(z, list) else round(z, 3) for q, z in r.items() if q != 'curve'})
json.dump(out, open(os.path.join(W, 'gen.json'), 'w'), indent=1)
