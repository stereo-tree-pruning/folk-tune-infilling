"""Which notes are changed? usage: ret.py refs FOLD | oracle | fit [B]
refs: s = -log p(note | notes before) and r = -log p(note | all other notes) for every note of the agreed reference tunes (network that has not seen the family)
fit : logistic regression of 'changed in the held-out tune' on s, v = s - r and controls, over the eligible notes; bootstrap over families; also a table of change rates by s and v"""
import sys, os, glob, json, pickle, numpy as np; from exp import W, A; from choice import CP, TAG
def refs(fold):
    import torch; from model import Net, surprise; D = 'cuda'; net = Net(A, (8, 5, 4, 7), T=250, d=192, L=4, h=6, p=.15).to(D); net.load_state_dict(torch.load(os.path.join(W, f'net_{fold}.pt'), weights_only=True)); net.eval(); out = {}; seen = {}
    for i, o in enumerate(pickle.load(open(CP, 'rb'))):
        if o['fold'] != fold or not o['ok'].any(): continue
        k = (o['frame'], o['x'].tobytes())
        if k not in seen: s, r = surprise(net, torch.tensor(o['x'], device=D, dtype=torch.long), torch.tensor(o['c'], device=D), 2048); seen[k] = np.stack([s.cpu().numpy(), r.cpu().numpy()]).astype(np.float32)
        out[i] = seen[k]
    pickle.dump(out, open(os.path.join(W, f'ref{TAG}_{fold}.pkl'), 'wb')); print('fold', fold, len(out), 'tunes', len(seen), 'references', flush=True)
def oracle():
    import synth as Y; out = {}
    for i, o in enumerate(pickle.load(open(CP, 'rb'))):
        if o['ok'].any(): Y.T = len(o['x']); s, r = Y.exact(o['x'][None] - 14)[:2]; out[i] = np.stack([s[0], r[0]])
    pickle.dump(out, open(os.path.join(W, f'ref{TAG}_0.pkl'), 'wb'))
COLS = ['s', 'v', 'dur', 'strong', 'beat', 'first', 'last', 'tonic', 'leap_in', 'leap_out', 't', 'early']
def table():
    import pandas as pd; C = pickle.load(open(CP, 'rb')); S = {}; [S.update(pickle.load(open(f, 'rb'))) for f in glob.glob(os.path.join(W, f'ref{TAG}_[0-9].pkl'))]; L = []
    for i, o in enumerate(C):
        if i not in S: continue
        t = np.flatnonzero(o['ok']); s, r = S[i][:, t].astype(float); x = o['x']; c = o['c'][t]; iv = np.abs(np.diff(x)); L.append(pd.DataFrame(dict(i=i, fam=o['fam'], oral=o['oral'], vocal=o['kind'] == 'vocal', ch=(o['y'][t] != x[t]) * 1, s=s, v=s - r, r=r, dur=np.log2(o['d'][t]), strong=(c[:, 1] == 1) * 1., beat=np.isin(c[:, 1], (1, 2, 3)) * 1., first=c[:, 2] % 2 * 1., last=c[:, 2] // 2 * 1., tonic=((x[t] - 14) % 12 == 0) * 1., leap_in=np.r_[0, iv][t] * 1., leap_out=np.r_[iv, 0][t] * 1., t=t / len(x), early=(t == 0) * 1.)))
    return pd.concat(L, ignore_index=True)
def lr(X, y, w, p=None):
    p = np.zeros(X.shape[1]) if p is None else p.copy()
    for _ in range(40):
        q = 1 / (1 + np.exp(-X @ p)); g = X.T @ (w * (y - q)) - 1e-6 * p; H = (X * (w * q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(len(p)); d = np.linalg.solve(H, g); p += d
        if np.abs(d).max() < 1e-8: break
    q = np.clip(1 / (1 + np.exp(-X @ p)), 1e-12, 1 - 1e-12); return p, float((w * (y * np.log(q) + (1 - y) * np.log(1 - q))).sum())
def fit(B=200):
    d = table(); g = np.random.default_rng(0); out = {}
    for nm, x in (('all', d), ('oral', d[d.oral]), ('written', d[~d.oral]), ('vocal', d[d.vocal]), ('instrumental', d[~d.vocal])):
        if x.fam.nunique() < 20: continue
        X = np.c_[np.ones(len(x)), x[COLS].to_numpy(float)]; y = x.ch.to_numpy(float); f = x.fam.astype('category').cat.codes.to_numpy(); m = f.max() + 1; one = np.ones(len(y)); p, L = lr(X, y, one); j = [0] + [k for k in range(3, X.shape[1])]; L0 = lr(X[:, j], y, one)[1]; Ls = lr(X[:, [k for k in range(X.shape[1]) if k != 2]], y, one)[1]
        Q = np.array([lr(X, y, np.bincount(g.integers(m, size=m), minlength=m)[f].astype(float), p)[0] for _ in range(B)]); ci = np.quantile(Q, [.025, .975], 0).T; out[nm] = dict(notes=len(y), fams=int(m), changed=float(y.mean()), coef={c: [float(p[k + 1]), *ci[k + 1].tolist()] for k, c in enumerate(COLS)}, ll=dict(controls=L0, plus_s=Ls, plus_s_v=L))
        print(nm, len(y), 'notes', m, 'families, changed', round(y.mean(), 3), '| ' + ' '.join(f"{c} {p[k + 1]:.2f} [{ci[k + 1][0]:.2f}, {ci[k + 1][1]:.2f}]" for k, c in enumerate(COLS[:2])), '| log-lik gain s', round(Ls - L0, 1), 'v', round(L - Ls, 1), flush=True)
    qs, qv = d.s.quantile([.2, .4, .6, .8]).to_numpy(), None; d['sb'] = np.searchsorted(qs, d.s); T = []
    for b in range(5): z = d[d.sb == b]; e = z.v.quantile([1 / 3, 2 / 3]).to_numpy(); T.append([[float(z.s[k].mean()), float(z.v[k].mean()), float(z.ch[k].mean()), int(k.sum())] for h in range(3) for k in [np.searchsorted(e, z.v) == h]])
    out['bins'] = T; json.dump(out, open(os.path.join(W, f'ret{TAG}.json'), 'w'), indent=1); print('change rate by fifth of s (rows) and third of v within it'); [print([round(c[2], 3) for c in r]) for r in T]
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; refs(int(a[0])) if c == 'refs' else oracle() if c == 'oracle' else fit(int(a[0]) if a else 200)
