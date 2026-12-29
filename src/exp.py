"""T5 pipeline. usage: exp.py prep KRN_GLOB META_CSV | train FOLD [steps] | align | fit
prep : notes relative to the tonic, known rhythm features, tune families, folds by family
train: one causal transformer per fold on all tunes whose family is not in the fold; s and r of every note of the held-out tunes
align: pairwise alignment inside each family, by rhythm only ('time') and by pitch and rhythm ('both'); kept = same scale degree and octave
fit  : P(kept) = 1 - e(z) + e(z) exp(-(a s - b v)), e logistic in the controls z; bootstrap over families"""
import sys, os, glob, json, csv, pickle, zlib, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('T5_OUT') or os.path.join(H, '..', 'results'); PK = os.path.join(W, 'tunes.pkl'); A = 40; FOLDS = 10; NETD, NETL, NETH = map(int, os.environ.get('T5_NET', '192,4,6').split(',')); NT = os.environ.get('T5_NETTAG', '')   # width, layers, heads; suffix of the saved network
DUR = [.25, .5, .75, 1, 1.5, 2, 3, 4]
def feats(N):
    ph = [n[6] for n in N]; T = len(N); o = np.zeros((T, 4), np.int64)
    for i, (m, dia, on, d, pos, met, p) in enumerate(N):
        o[i, 0] = int(np.argmin([abs(np.log2(float(d) / x)) for x in DUR])); q = -1 if pos is None or met is None else float(pos)
        o[i, 1] = 0 if q < 0 else 1 if q == 0 else 2 if met and q == float(met) / 2 and float(met) in (4, 2, 6) else 3 if q == int(q) else 4; o[i, 2] = (i == 0 or ph[i - 1] != p) + 2 * (i == T - 1 or ph[i + 1] != p); o[i, 3] = 0 if met is None else {2: 1, 3: 2, 4: 3, 6: 4, 1.5: 5}.get(float(met), 6)
    return o
def prep(pat, meta):
    sys.path.insert(0, H); import kern; M = {r[0]: r for r in csv.reader(open(meta, encoding='utf-8', errors='replace'))} if os.path.exists(meta) else {}; out, skip = [], {}
    for f in sorted(glob.glob(pat, recursive=True)):
        try: r = kern.read(f)
        except Exception as e: skip[type(e).__name__] = skip.get(type(e).__name__, 0) + 1; continue
        N = r['notes']; why = 'no tonic' if r['tonic'] is None else 'length' if not 12 <= len(N) <= 250 else None
        if why: skip[why] = skip.get(why, 0) + 1; continue
        m = np.array([n[0] for n in N]); t = r['tonic'][0] + 12 * round((m.mean() - 5 - r['tonic'][0]) / 12); x = m - t + 14
        if x.min() < 0 or x.max() >= A: skip['range'] = skip.get('range', 0) + 1; continue
        k = M.get(r['id']); fam = k[13] if k and k[13] else ''; out.append(dict(id=r['id'], x=x.astype(np.int64), c=feats(N), on=np.array([float(n[2]) for n in N]), d=np.array([float(n[3]) for n in N]), ph=np.array([n[6] for n in N]), fam=fam, oral=bool(k and k[19]), kind=k[15] if k else '', src=k[2] if k else '', fold=zlib.crc32((fam.split('_')[0] or r['id']).encode()) % FOLDS))
    pickle.dump(out, open(PK, 'wb')); print(len(out), 'tunes', sum(len(o['x']) for o in out), 'notes; skipped', skip)
def train(fold, steps, tag=''):
    import torch; from model import Net, train as fit_, nll, surprise; sd = fold + 1000 * bool(tag); torch.manual_seed(sd); D = 'cuda'; g = np.random.default_rng(sd); X = pickle.load(open(PK, 'rb')); te = [o for o in X if o['fold'] == fold]; NF = {}; [NF.__setitem__(o['fam'], NF.get(o['fam'], 0) + 1) for o in X if o['fam']]; key = [o['fold'] == fold and NF.get(o['fam'], 0) >= 4 for o in X]; bad = {int(q) for l in np.load(os.path.join(W, 'links.npy')) for p, q in (l, l[::-1]) if key[p]}; tr = [o for i, o in enumerate(X) if o['fold'] != fold and i not in bad]; print('left out as linked', sum(X[i]['fold'] != fold for i in bad), 'of', sum(o['fold'] != fold for o in X), flush=True); va = tr[::20]; tr = [o for i, o in enumerate(tr) if i % 20]; T = 250
    fams = {o['fam'] for o in va if o['fam']}; tr = [o for o in tr if o['fam'] not in fams]
    def pad(B):
        n = max(len(o['x']) for o in B); x = np.full((len(B), n), -1); c = np.zeros((len(B), n, 4), np.int64)
        for i, o in enumerate(B): x[i, :len(o['x'])] = o['x']; c[i, :len(o['x'])] = o['c']
        return torch.tensor(x, dtype=torch.long, device=D), torch.tensor(c, device=D)
    net = Net(A, (8, 5, 4, 7), T=T, d=NETD, L=NETL, h=NETH, p=.15).to(D); V = [pad(va[i:i + 64]) for i in range(0, len(va), 64)]
    @torch.no_grad()
    def val(): net.eval(); r = [nll(net, *b) for b in V]; net.train(); return sum(l.sum().item() for l, _ in r) / sum(m.sum().item() for _, m in r)
    def get():
        x, c = pad([tr[i] for i in g.integers(len(tr), size=64)]); k = torch.randint(-2, 3, (len(x), 1), device=D); y = torch.where(x >= 0, x, x); return y, c
    e = fit_(net, get, steps, 1e-3, max(1, steps // 10), val); torch.save(net.state_dict(), os.path.join(W, f'net_{fold}{tag}.pt')); out = {}
    if tag: print('fold', fold, tag, 'val nll', round(e, 4)); return
    te = [o for o in te if NF.get(o['fam'], 0) >= 4]; te = [te[i] for i in np.random.default_rng(0).permutation(len(te))[:int(os.environ.get('T5_NSUR', 200))]]   # a sample for descriptive numbers; the analysis uses ret.py and choice.py
    for o in te: s, r = surprise(net, torch.tensor(o['x'], device=D), torch.tensor(o['c'], device=D), 2048); out[o['id']] = (s.cpu().numpy(), r.cpu().numpy())
    pickle.dump(out, open(os.path.join(W, f'sur_{fold}.pkl'), 'wb')); print('fold', fold, 'train', len(tr), 'val nll', round(e, 4), 'tunes', len(te), 'mean s, r', *(round(float(np.concatenate([v[i] for v in out.values()]).mean()), 4) for i in (0, 1)))
def nw(S, gap):
    n, m = S.shape; F = np.zeros((n + 1, m + 1)); F[1:, 0] = gap * np.arange(1, n + 1); F[0, 1:] = gap * np.arange(1, m + 1); J = np.arange(1, m + 1) * gap
    for i in range(1, n + 1):
        b = np.maximum(F[i - 1, :-1] + S[i - 1], F[i - 1, 1:] + gap); F[i, 1:] = np.maximum(np.maximum.accumulate(np.r_[F[i, 0], b - J]) + np.r_[0, J], 0 * np.r_[0, J] - 1e18)[1:]
    i, j, out = n, m, []
    while i and j:
        if abs(F[i, j] - F[i - 1, j - 1] - S[i - 1, j - 1]) < 1e-9: out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif abs(F[i, j] - F[i - 1, j] - gap) < 1e-9: i -= 1
        else: j -= 1
    return out[::-1], F[n, m]
def align():
    X = pickle.load(open(PK, 'rb')); G = {}; [G.setdefault(o['fam'], []).append(o) for o in X if o['fam']]; g = np.random.default_rng(0); R = {k: {} for k in ('time', 'both')}; np_ = 0
    for fam, T in G.items():
        if len(T) < 2: continue
        for a in range(len(T)):
            others = [b for b in range(len(T)) if b != a]; others = list(g.permutation(others)[:12]); p = T[a]; n = len(p['x']); K = {k: np.zeros((2, n)) for k in R}
            for b in others:
                q = T[b]; c = ((p['c'][:, None, 1:3] == q['c'][None, :, 1:3]) * [.5, .5]).sum(-1) + (p['c'][:, None, 0] == q['c'][None, :, 0]) * .5 - np.abs(np.arange(n)[:, None] / n - np.arange(len(q['x']))[None] / len(q['x'])) * 4 - .5; pi = 1 - np.minimum(np.abs(p['x'][:, None] - q['x'][None]), 6) / 3; np_ += 1
                for k, S in (('time', c), ('both', c + pi)):
                    al, sc = nw(S, -.6)
                    if al: i, j = np.array(al).T; K[k][1, i] += 1; K[k][0, i] += p['x'][i] == q['x'][j]
            for k in R: R[k][p['id']] = K[k]
    pickle.dump(R, open(os.path.join(W, 'kept.pkl'), 'wb')); print(np_, 'pairs'); [print(k, 'kept', round(sum(v[0].sum() for v in r.values()) / max(1, sum(v[1].sum() for v in r.values())), 3), 'aligned', round(np.mean([(v[1] > 0).mean() for v in r.values()]), 3)) for k, r in R.items()]
def table(kind):
    import pandas as pd; X = {o['id']: o for o in pickle.load(open(PK, 'rb'))}; R = pickle.load(open(os.path.join(W, 'kept.pkl'), 'rb'))[kind]; S = {}; [S.update(pickle.load(open(f, 'rb'))) for f in glob.glob(os.path.join(W, 'sur_*.pkl'))]; L = []
    for i, k in R.items():
        if i not in S: continue
        o = X[i]; s, r = S[i]; iv = np.abs(np.diff(o['x'], prepend=o['x'][0])); L.append(pd.DataFrame(dict(id=i, fam=o['fam'], oral=o['oral'], kind=o['kind'], t=np.arange(len(s)) / len(s), s=s, r=r, v=s - r, k=k[0], n=k[1], dur=np.log2(o['d']), strong=o['c'][:, 1] == 1, beat=np.isin(o['c'][:, 1], (1, 2, 3)), first=o['c'][:, 2] % 2, last=o['c'][:, 2] // 2, step=iv, tonic=(o['x'] - 14) % 12 == 0)))
    d = pd.concat(L); return d[d.n > 0].reset_index(drop=True)
Z = ['dur', 'strong', 'beat', 'first', 'last', 'tonic', 't']
def mle(d, w=None, p0=None):
    from scipy.optimize import minimize; z = np.c_[np.ones(len(d)), d[Z].astype(float).to_numpy()]; s, v, k, n = (d[c].to_numpy(float) for c in 'svkn'); w = np.ones(len(d)) if w is None else w; M = (w * n).sum()
    def f(p):
        e = 1 / (1 + np.exp(-z @ p[2:])); u = np.clip(p[0] * s - p[1] * v, 1e-6, 40); x = np.exp(-u); on = (p[0] * s - p[1] * v > 1e-6) & (p[0] * s - p[1] * v < 40); P = np.clip(1 - e * (1 - x), 1e-9, 1 - 1e-9); dl = w * (k / P - (n - k) / (1 - P)); du = -dl * e * x * on; de = -dl * (1 - x) * e * (1 - e); return -(w * (k * np.log(P) + (n - k) * np.log(1 - P))).sum() / M, -np.r_[(du * s).sum(), -(du * v).sum(), z.T @ de] / M
    return minimize(f, np.r_[.5, .2, 0, np.zeros(len(Z))] if p0 is None else p0, jac=True, method='L-BFGS-B').x
def fit(B=200):
    g = np.random.default_rng(1); out = {}
    for kind in ('time', 'both'):
        d = table(kind)
        for nm, x in (('all', d), ('oral', d[d.oral]), ('written', d[~d.oral])):
            if x.fam.nunique() < 5: continue
            p = mle(x); c = x.fam.astype('category').cat.codes.to_numpy(); m = c.max() + 1; Q = np.array([mle(x, np.bincount(g.integers(m, size=m), minlength=m)[c].astype(float), p)[:2] for _ in range(B)]); ra = Q[:, 1] / Q[:, 0]; out[f'{kind}_{nm}'] = dict(notes=len(x), fams=int(m), a=p[0], b=p[1], ratio=p[1] / p[0], a_ci=list(np.quantile(Q[:, 0], [.025, .975])), b_ci=list(np.quantile(Q[:, 1], [.025, .975])), ratio_ci=list(np.quantile(ra, [.025, .975]))); print(kind, nm, json.dumps(out[f'{kind}_{nm}'], default=lambda z: round(float(z), 4)), flush=True)
    json.dump(out, open(os.path.join(W, 'fit.json'), 'w'), indent=1, default=float)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; prep(*a) if c == 'prep' else train(int(a[0]), int(a[1]) if len(a) > 1 else 6000, *a[2:3]) if c == 'train' else align() if c == 'align' else fit(int(a[0]) if a else 200)
