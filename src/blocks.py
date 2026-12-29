"""Changes in clusters of any shape. usage: blocks.py tables clean|mixed|all | fit clean|mixed|all [B] | check | cover      (environment as in choice.py)
A block joins changed notes with fewer than two unchanged notes between them; the two reference notes on each side are aligned and unchanged. All changed notes S of a block are refilled together, given the unchanged ones.
clean: every changed note has an original on which the family agrees; mixed: also blocks with changed notes on whose original the family disagrees (the majority note stands for it); all: also blocks in which the tune lacks notes of the reference, which are taken out of the reference
whole: log p(y_S | all notes outside S); past: sum over S of log p(y_i | notes before i, changed ones included). Too many refills to enumerate: J = 512 alternatives per block, half from K(y - c) freq(y) and half note by note from K(y - c) p(y | before), K(k) = exp(-|k| / 4), y_i != c_i.
fit: conditional logit on the sampled alternatives and the real refill, each weighted by its number of draws (the real one counts once more) over its probability of being drawn (McFadden 1978), terms as in runs.py. check: the same estimator on runs of 1, 2 and 3 notes against the exact one"""
import sys, os, json, glob, pickle, numpy as np; from exp import W, PK, A; import choice as C, runs as Rn
TAG = C.TAG; J = 512; MAXS = 12; IV = 12; KER = -np.abs(np.arange(A)[:, None] - np.arange(A)[None]) / 4.      # KER[c, y]
def blocks(o, kind):
    """yields (positions of S in the reference used, reference, known features, new notes, number of changed notes with an agreed original, first position, inserted)"""
    t, L, x, y = o['t'], len(o['x']), o['x'], o['y']
    if not len(t): return
    T = set(t.tolist()); D = np.flatnonzero(y != x); g = [[D[0]]]
    for i in D[1:]: g.append([i]) if i - g[-1][-1] > 2 else g[-1].append(i)
    for b in g:
        k = sum(i in T for i in b); gap = [i for i in b if y[i] < 0]; S = [i for i in b if y[i] >= 0]
        if not k or kind != 'all' and gap or kind == 'clean' and k < len(b) or not all(0 <= y[i] < A for i in S): continue
        ins = bool((np.diff(o['pos'][[i for i in range(max(0, b[0] - 2), min(L, b[-1] + 3)) if i not in gap]]) != 1).any())
        keep = np.ones(L, bool); keep[gap] = False; new = np.cumsum(keep) - 1; yield new[S], x[keep], o['c'][keep], y[S].astype(int), k, int(b[0]), ins
def lse(v): return np.logaddexp.reduce(v)
def table(net, S, x, c, y, u, g):
    """alternatives with weights: Y (m x |S|), log p(run | rest) up to a constant, log p(run | before), log of draws over probability of a draw, index of the real refill, normaliser of the first"""
    import torch; D = 'cuda'; n = len(S); K = torch.as_tensor(KER[x[S]], device=D).clone(); K[torch.arange(n), torch.as_tensor(x[S], device=D, dtype=torch.long)] = -1e9; q0 = (K + torch.as_tensor(u, device=D)).log_softmax(-1); xx, cc = torch.as_tensor(x, device=D, dtype=torch.long), torch.as_tensor(c, device=D); gen = torch.Generator(D).manual_seed(int(g.integers(2 ** 31))); last = int(S[-1])
    def run(Y, end):
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16): return net(Y[:, :end], cc[:end].expand(len(Y), -1, -1)).double()
    s = torch.as_tensor(S, device=D); idx = torch.arange(n, device=D)
    def draw(K, q0, extra):
        a = torch.stack([torch.multinomial(q0[i].exp(), J // 2, True, generator=gen) for i in range(n)], 1); Y = xx.repeat(J // 2, 1)
        for i in range(n): l = run(Y, int(S[i]) + 1)[:, S[i]]; Y[:, S[i]] = torch.multinomial((l + K[i]).softmax(-1), 1, generator=gen)[:, 0]
        a, inv, cnt = torch.unique(torch.cat([a, Y[:, s], *extra]), dim=0, return_inverse=True, return_counts=True); Y = xx.repeat(len(a), 1); Y[:, s] = a; l = run(Y, len(x)); ls = l[:, s]; past = ls.gather(-1, a[..., None])[..., 0].sum(1); whole = l.gather(-1, Y[..., None])[..., 0][:, int(S[0]):].sum(1); d1 = (ls + K).log_softmax(-1).gather(-1, a[..., None])[..., 0].sum(1); return a, inv, cnt.double(), past, whole, torch.logaddexp(q0[idx, a].sum(1), d1) - np.log(2)
    a, inv, cnt, past, whole, pi = draw(K, q0, [torch.as_tensor(y, device=D)[None]]); real = int(inv[-1])
    KF = torch.as_tensor(KER[x[S]], device=D); _, _, c2, _, w2, p2 = draw(KF, (KF + torch.as_tensor(u, device=D)).log_softmax(-1), []); z = (c2.log() + w2 - p2).logsumexp(0) - np.log(J)      # normaliser of p(run | rest) over all runs, unchanged notes allowed
    f = lambda v: v.cpu().numpy(); return f(a).astype(np.int8), f(whole - z).astype(np.float32), f(past).astype(np.float32), f(cnt.double().log() - pi).astype(np.float32), real
def tables(kind):
    P = pickle.load(open(C.CP, 'rb')); u = Rn.freq(); nets = {}; out = []; cut = [0, 0]; g = np.random.default_rng(5)
    for o in sorted(P, key=lambda o: o['fold']):
        for S, x, c, y, k, t, ins in blocks(o, kind):
            if len(S) > MAXS: cut[0] += 1; cut[1] += k; continue
            f = o['fold']; nets = nets if f in nets else {f: Rn.load(f)}; a, w, p, q, r = table(nets[f], S, x, c, y, u, g); out.append(dict(fam=o['fam'], id=o['id'], t=t, k=k, S=S, c=x[S], y=y, ins=ins, Y=a, w=w, p=p, q=q, r=r))
    pickle.dump(out, open(os.path.join(W, f'blocks{TAG}_{kind}.pkl'), 'wb')); print(kind, len(out), 'blocks', sum(z['k'] for z in out), 'changed notes', len({z['fam'] for z in out}), 'families; too long', cut, flush=True)
def design(Z, u):
    m = max(len(z['Y']) for z in Z); F = np.zeros((len(Z), m, 3 + 2 * IV + 1)); off = np.full((len(Z), m), -1e9); r = np.array([z['r'] for z in Z])
    for i, z in enumerate(Z):
        Y = z['Y'].astype(int); n = len(Y); us = u[Y].sum(1); iv = Y - z['c']; mx = lambda v: np.logaddexp(v.astype(float) + np.log(.999), us + np.log(.001)); near = np.diff(z['S']) == 1
        F[i, :n, 0], F[i, :n, 1], F[i, :n, 2] = mx(z['w']), mx(z['p']), us
        for j, k in enumerate([k for k in range(-IV, IV + 1) if k]): F[i, :n, 3 + j] = (iv == k).sum(1)
        if near.any(): F[i, :n, -1] = ((np.diff(iv, axis=1) == 0) & near).sum(1)
        off[i, :n] = z['q']
    return F, off, r
def est(Z, u, B, g):
    _, fam = np.unique([z['fam'] for z in Z], return_inverse=True); m = fam.max() + 1; F, off, y = design(Z, u); G, O = C.gpu(F, off); p, v = C.logit(G, O, y); b = np.array([C.logit(G, O, y, np.bincount(g.integers(m, size=m), minlength=m)[fam].astype(float), p)[0][:3] for _ in range(B)]); ci = np.quantile(b, [.025, .975], 0).T; k = F.shape[2]
    ll = {nm: C.logit(G[..., c], O, y)[1] / len(y) for nm, c in (('none', list(range(2, k))), ('past', list(range(1, k))), ('whole', [0, *range(2, k)]))}
    return dict(blocks=len(Z), changes=int(sum(z['k'] for z in Z)), fams=int(m), w=float(p[0]), w_ci=ci[0].tolist(), b=float(p[1]), b_ci=ci[1].tolist(), w_minus_b=np.quantile(b[:, 0] - b[:, 1], [.025, .975]).tolist(), u=float(p[2]), keep=float(p[-1]), gain=dict(past=float(ll['past'] - ll['none']), whole=float(ll['whole'] - ll['none']), both=float(v / len(y) - ll['none'])))
def fit(kind, B=200):
    u = Rn.freq(); g = np.random.default_rng(0); Z = pickle.load(open(os.path.join(W, f'blocks{TAG}_{kind}.pkl'), 'rb')); res = {}
    for nm, s in dict(all=lambda z: True, no_inserted=lambda z: not z['ins'], len1=lambda z: len(z['S']) == 1, len2=lambda z: len(z['S']) == 2, len3=lambda z: len(z['S']) == 3, len2_12=lambda z: len(z['S']) > 1, len4_12=lambda z: len(z['S']) > 3).items():
        z = [q for q in Z if s(q)]; found = len(z)
        if len({q['fam'] for q in z}) < 20: continue
        r = res[nm] = est(z, u, B, g); print(f"{kind} {nm}: {found} blocks {r['changes']} changes {r['fams']} families | w {r['w']:.2f} [{r['w_ci'][0]:.2f}, {r['w_ci'][1]:.2f}] b {r['b']:.2f} [{r['b_ci'][0]:.2f}, {r['b_ci'][1]:.2f}] w-b [{r['w_minus_b'][0]:.2f}, {r['w_minus_b'][1]:.2f}] | gain past {r['gain']['past']:.3f} whole {r['gain']['whole']:.3f} both {r['gain']['both']:.3f}", flush=True)
    json.dump(res, open(os.path.join(W, f'blocks{TAG}_{kind}.json'), 'w'), indent=1)
def cover():
    P = pickle.load(open(C.CP, 'rb')); n = sum(len(o['t']) for o in P)
    for kind in ('clean', 'mixed', 'all'): Q = [(len(b[0]), b[4]) for o in P for b in blocks(o, kind)]; print(kind, n, 'changes; covered', sum(k for s, k in Q), 'up to', MAXS, 'notes', sum(k for s, k in Q if s <= MAXS), 'blocks', len(Q))
def check():
    """sampled against exact alternatives: the runs of runs.py (tables of 1, 2 and 3 notes must exist)"""
    u = Rn.freq(); Z = pickle.load(open(os.path.join(W, f'blocks{TAG}_clean.pkl'), 'rb'))
    for n in (1, 2, 3):
        E = {(z['id'], z['t']): z for z in pickle.load(open(os.path.join(W, f'runs{TAG}_{n}.pkl'), 'rb'))}; S = {(z['id'], z['t']): z for z in Z if len(z['S']) == n and (np.diff(z['S']) == 1).all()}; K = sorted(set(E) & set(S)); F, o, y = Rn.design([E[k] for k in K], u); pe = C.logit(F, o, y)[0]; F, o, y = design([S[k] for k in K], u); ps = C.logit(F, o, y)[0]
        d = [np.abs((S[k]['p'][S[k]['r']]) - E[k]['p'][int(np.flatnonzero((Rn.cands(E[k]['c']) == E[k]['y']).all(1))[0])]) for k in K]; dw = [S[k]['w'][S[k]['r']] - (E[k]['w'] - lse(E[k]['w'].astype(float)))[int(np.flatnonzero((Rn.cands(E[k]['c']) == E[k]['y']).all(1))[0])] for k in K]; print(n, len(E), len(S), 'common', len(K), 'exact w b u', np.round(pe[:3], 3), 'sampled', np.round(ps[:3], 3), '| log p(before) largest difference', round(float(np.max(d)), 3), '| log p(rest), median and 95% absolute difference', round(float(np.median(np.abs(dw))), 3), round(float(np.quantile(np.abs(dw), .95)), 3), flush=True)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(tables=lambda: tables(a[0]), fit=lambda: fit(a[0], int(a[1]) if len(a) > 1 else 200), cover=cover, check=check)[c]()
