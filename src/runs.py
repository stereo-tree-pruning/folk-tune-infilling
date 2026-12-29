"""Changes of several neighbouring notes. usage: runs.py sim whole|past|freq OUTDIR | tables N | fit [B]      (environment as in choice.py; run choice.py cons first)
tables: every maximal run of exactly N changed notes (N = 1, 2, 3) with an agreed original, whose two neighbours on each side are aligned and unchanged (field ins: the tune has further notes in between that the reference lacks): log p(run | all other notes) and
        log p(run | notes before) for all candidate runs, by substitution in one causal model. Candidates: all pitches for N <= 2, within 7 semitones of the original for N = 3
fit   : P(y) ~ exp(w log p(y | rest) + b log p(y | before) + u sum_i log p(y_i) + sum_i g(y_i - c_i) + s #{i: y_i+1 - y_i = c_i+1 - c_i}), every y_i different from its original c_i; bootstrap over families; at most 1,100 runs, drawn at random (only the simulated families have more)
sim   : families as in semi.py, but on every branch whole runs of 1, 2 or 3 notes (probabilities .6, .3, .1; a run starts at a note with probability .03) are drawn again jointly, from K(y - c) p(run | rest), K p(run | before) or K prod_i p(y_i)"""
import sys, os, glob, json, pickle, shutil, itertools, numpy as np; from exp import W, PK, A, FOLDS; import choice as C
TAG = C.TAG; R3 = 7
def cands(c):
    n = len(c); return np.array(list(itertools.product(*[range(A) if n < 3 else range(v - R3, v + R3 + 1) for v in c])))
def score(net, x, c, t, Y):
    """x: tune, c: its known features, t: first note of the run, Y: candidates m x n. Unnormalised log p(run | rest) and log p(run | before)"""
    import torch; D = 'cuda'; n = Y.shape[1]; ok = ((Y >= 0) & (Y < A)).all(1); T = len(x); xx = torch.as_tensor(x, device=D, dtype=torch.long); cc = torch.as_tensor(c, device=D); Yt = torch.as_tensor(np.where(ok[:, None], Y, 0), device=D, dtype=torch.long); w, p = [], []
    with torch.no_grad():
        for k in range(0, len(Y), bs := max(64, 160000 // T)):
            y = xx.repeat(len(Yt[k:k + bs]), 1); y[:, t:t + n] = Yt[k:k + bs]
            with torch.autocast('cuda', torch.bfloat16): l = net(y, cc.expand(len(y), -1, -1))
            l = l.gather(-1, y[..., None])[..., 0].double(); w.append(l[:, t:].sum(1)); p.append(l[:, t:t + n].sum(1))
    w, p = torch.cat(w).cpu().numpy(), torch.cat(p).cpu().numpy(); w[~ok] = p[~ok] = -1e9; return w, p
def load(f, d=W):
    import torch; from model import Net; n = Net(A, (8, 5, 4, 7), T=250, d=192, L=4, h=6, p=.15).to('cuda'); n.load_state_dict(torch.load(os.path.join(d, f'net_{f}.pt'), weights_only=True)); return n.eval()
def freq(): X = pickle.load(open(PK, 'rb')); u = np.bincount(np.concatenate([o['x'] for o in X]), minlength=A) + .5; return np.log(u / u.sum())
def runs(o, n):
    """first notes of the runs of exactly n changed notes"""
    L = len(o['x']); ch = np.zeros(L, bool); ch[o['t']] = True; same = o['y'] == o['x']; out = []
    for t in o['t']:
        if t + n <= L and ch[t:t + n].all() and all(k < 0 or k >= L or same[k] for k in (t - 2, t - 1, t + n, t + n + 1)): out.append(int(t))
    return out
def tables(n):
    out = []; nets = {}; cut = 0; P = pickle.load(open(C.CP, 'rb'))
    for o in sorted(P, key=lambda o: o['fold']):
        for t in runs(o, n):
            f = o['fold']; nets = nets if f in nets else {f: load(f)}; c, y = o['x'][t:t + n], o['y'][t:t + n]
            if n == 3 and np.abs(y - c).max() > R3: cut += 1; continue
            Y = cands(c); w, p = score(nets[f], o['x'], o['c'], t, Y); out.append(dict(fam=o['fam'], id=o['id'], t=t, ins=C.inserted(o, t, n), c=c, y=y, w=w.astype(np.float32), p=p.astype(np.float32)))
    pickle.dump(out, open(os.path.join(W, f'runs{TAG}_{n}.pkl'), 'wb')); print(n, len(out), 'runs', len({o['fam'] for o in out}), 'families; outside the candidates', cut)
def design(Z, u):
    n = len(Z[0]['c']); F, off, yi = [], [], []; lse = lambda v: v - np.logaddexp.reduce(v)
    for z in Z:
        Y = cands(z['c']); ok = ((Y >= 0) & (Y < A)).all(1); us = np.where(ok, u[np.clip(Y, 0, A - 1)].sum(1), -1e9); q = [np.logaddexp(lse(v.astype(float)) + np.log(.999), us + np.log(.001)) for v in (z['w'], z['p'])]; iv = Y - z['c']
        f = [np.where(ok, v, 0) for v in (*q, us)] + [(iv == k).sum(1) * 1. for k in range(-C.IV, C.IV + 1) if k and (n < 3 or abs(k) <= R3)] + ([(np.diff(iv, axis=1) == 0).sum(1) * 1.] if n > 1 else []); F.append(np.stack(f, -1)); off.append(np.where(ok & (iv != 0).all(1), 0, -1e9)); yi.append(int(np.flatnonzero((Y == z['y']).all(1))[0]))
    return np.stack(F), np.stack(off), np.array(yi)
def fit(B=200):
    u = freq(); res = {}; g = np.random.default_rng(0)
    for n, key in ((1, '1'), (2, '2'), (3, '3'), (1, '1_whole'), (2, '2_whole'), (3, '3_whole')):     # _whole: without the runs that have a further note next to them which the reference lacks
        f = os.path.join(W, f'runs{TAG}_{n}.pkl')
        if not os.path.exists(f): continue
        Z = [z for z in pickle.load(open(f, 'rb')) if key == str(n) or not z['ins']]; found = len(Z); Z = [Z[i] for i in sorted(np.random.default_rng(3).permutation(found)[:1100])]; _, fam = np.unique([z['fam'] for z in Z], return_inverse=True); m = fam.max() + 1; F, off, y = design(Z, u); G, O = C.gpu(F, off); p, v = C.logit(G, O, y); b = np.array([C.logit(G, O, y, np.bincount(g.integers(m, size=m), minlength=m)[fam].astype(float), p)[0][:3] for _ in range(B)]); ci = np.quantile(b, [.025, .975], 0).T
        k = F.shape[2]; ll = {nm: C.logit(G[..., c], O, y)[1] / len(y) for nm, c in (('none', list(range(2, k))), ('past', list(range(1, k))), ('whole', [0, *range(2, k)]))}; ll['both'] = v / len(y)
        res[key] = dict(found=found, runs=len(Z), fams=int(m), w=float(p[0]), w_ci=ci[0].tolist(), b=float(p[1]), b_ci=ci[1].tolist(), u=float(p[2]), keep=float(p[-1]) if n > 1 else None, gain={a: float(q - ll['none']) for a, q in ll.items()}, share_same=float(np.mean([(np.diff(z['y'] - z['c']) == 0).all() for z in Z])))
        r = res[key]; print(f"{key}: {r['runs']} runs {m} families | whole {r['w']:.2f} [{ci[0][0]:.2f}, {ci[0][1]:.2f}] past {r['b']:.2f} [{ci[1][0]:.2f}, {ci[1][1]:.2f}] | gain past {r['gain']['past']:.3f} whole {r['gain']['whole']:.3f} both {r['gain']['both']:.3f} | shifted together {r['share_same']:.2f} coefficient {r['keep']}", flush=True)
    json.dump(res, open(os.path.join(W, f'runs{TAG}.json'), 'w'), indent=1)
def sim(mode, out):
    os.makedirs(out, exist_ok=True); g = np.random.default_rng(23); X = pickle.load(open(PK, 'rb')); u = freq(); G = {}; [G.setdefault(o['fam'], []).append(o) for o in X if o['fam']]; G = {f: T for f, T in sorted(G.items()) if len(T) >= 4}; nets = {}; Q = [o for o in X if o['fam'] not in G]; cnt = np.zeros(4, int)
    def child(o, net):
        x = o['x'].copy(); T = len(x); t = 0
        while t < T:
            if g.random() < .03:
                n = min(int(g.choice([1, 2, 3], p=[.6, .3, .1])), T - t); c = o['x'][t:t + n]; Y = cands(c); ok = ((Y >= 0) & (Y < A)).all(1) & (Y != c).all(1); w, p = score(net, o['x'], o['c'], t, Y) if mode != 'freq' else (0, 0); q = w if mode == 'whole' else p if mode == 'past' else u[np.clip(Y, 0, A - 1)].sum(1)
                x[t:t + n] = Y[int(np.argmax(np.where(ok, q - np.abs(Y - c).sum(1) / 4. + g.gumbel(size=len(Y)), -np.inf)))]; cnt[n] += 1; t += n + 1
            else: t += 1
        keep = g.random(T) > .02; keep[0] = True; d = o['d'].copy()
        for i in np.flatnonzero(~keep): d[np.flatnonzero(keep[:i])[-1]] += d[i]
        return dict(o, x=x[keep], c=o['c'][keep], d=d[keep], on=o['on'][keep], ph=o['ph'][keep])
    for fam, T in G.items():
        f = (T[0]['fold'] + 1) % FOLDS; nets.setdefault(f, load(f)); L = np.array([len(o['x']) for o in T]); leaves = [dict(T[int(np.abs(L - np.median(L)).argmin())])]; N = min(12, len(T))
        while len(leaves) < N: i = g.integers(len(leaves)); p = leaves.pop(i); leaves += [child(p, nets[f]), child(p, nets[f])]
        Q += [dict(o, id=f'{fam}_{i}', oral=T[i]['oral'], kind='semi') for i, o in enumerate(leaves)]
    pickle.dump(Q, open(os.path.join(out, 'tunes.pkl'), 'wb')); [shutil.copy(f, out) for f in glob.glob(os.path.join(W, 'net_[0-9].pt'))]; print(mode, len(G), 'families; runs of 1, 2, 3 notes', cnt[1:])
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; sim(*a) if c == 'sim' else tables(int(a[0])) if c == 'tables' else fit(int(a[0]) if a else 200)
