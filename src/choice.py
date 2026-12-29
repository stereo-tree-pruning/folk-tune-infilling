"""Which note replaces a changed note? A conditional logit over the pitches other than the original one.
usage: choice.py cons | tables FOLD | oracle | fit [B]     (environment: T5_OUT folder, T5_ALIGN both|time, T5_TAG suffix, T5_VOTES, T5_NEAR unchanged notes on each side, T5_NET and T5_NETTAG)
T5_REST=1 : the tunes that the draw of at most CAP per family left out, in random groups of at most CAP, each treated like a family of its own; the bootstrap still draws whole families
cons  : families of 4 or more tunes (at most CAP): for every tune b, align the others to their most central member a. Eligible notes: at least VOTES other tunes agree
        without exception. ch = notes of b that differ from the agreed note. sis: b has a sister tune d (reciprocal nearest neighbours) that has the agreed note, so that the change is on the branch of b
tables: for every changed note, log p(y | notes before, next k notes of the reference) for all pitches y and k in HOR, by substitution in one causal model
        isolated: the two notes before and after are aligned and unchanged. Tunes are transposed to the frame; a tune that shares less than MINSAME with the frame is left out
fit   : P(y) ~ exp( w log p_whole(y) + p log p_past(y) + u log p(y) + g(y - original) ), g free for every interval up to an octave; bootstrap over families"""
import sys, os, glob, json, pickle, numpy as np; from exp import W, PK, A, NETD, NETL, NETH, NT; from align import nw; import numba as nb
TAG = os.environ.get('T5_TAG', ''); AL = os.environ.get('T5_ALIGN', 'both'); CAP = 12; REST = os.environ.get('T5_REST') == '1'; VOTES = int(os.environ.get('T5_VOTES', '3')); NEAR = int(os.environ.get('T5_NEAR', '2')); HOR = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 999]; CP = os.path.join(W, f'chg{TAG}.pkl'); IV = 12
def meta():
    import csv; r = lambda f: list(csv.reader(open(f, encoding='utf-8', errors='replace'))); R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'mtc_full', 'MTC-FS-INST-2.0', 'metadata', 'MTC-FS-INST-2.0')
    if not os.path.exists(R + '.csv'): return {}     # synthetic families without the collection
    yr = lambda t: next((int(z) for z in __import__('re').findall(r'1[4-9]\d\d|20[01]\d', t)), 0); S = {x[0]: yr(x[5]) or yr(x[4]) for x in r(R + '-sources.csv')}; return {x[0]: (x[1], yr(x[6]) or S.get(x[2], 0), x[2]) for x in r(R + '.csv')}
MINSAME = float(os.environ.get('T5_MINSAME', '.5'))
def feat(o): c = o['c']; return np.stack([c[:, 1], c[:, 2], c[:, 0]], 1).astype(np.int64)
@nb.njit(cache=True)
def _score(x, f, y, h, both):
    n, m = len(x), len(y); S = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            v = .5 * (f[i, 0] == h[j, 0]) + .5 * (f[i, 1] == h[j, 1]) + .5 * (f[i, 2] == h[j, 2]) - .5 - 4 * abs(i / n - j / m)
            if both: v += 1 - min(abs(x[i] - y[j]), 6) / 3
            S[i, j] = v
    return S
def pair(p, q):
    """best alignment of q to p over transpositions of q; the shift is chosen with pitches in the score, also when AL is 'time'"""
    x, y, f, h = p['x'], q['x'], feat(p), feat(q); H = np.bincount(x, minlength=A + 40) / len(x); sh = []
    for k in range(-14, 15): z = y + k; z = z[z >= 0]; sh.append((np.minimum(H, np.bincount(z, minlength=A + 40)[:A + 40] / len(y)).sum(), -abs(k), k))
    best = None
    for k in {0} | {k for _, _, k in sorted(sh)[-6:]}:
        al, sc = nw(_score(x, f, y + k, h, True), -.6); sc -= .02 * (k != 0) * len(x) * (k % 12 != 0)
        if best is None or sc > best[0]: best = (sc, k, al)
    sc, k, al = best
    if AL == 'time': al, _ = nw(_score(x, f, y + k, h, False), -.6)
    return al, sc, k
def cons():
    """as described above; every tune is transposed to the frame of a, tunes that share less than MINSAME of their aligned notes with the frame do not vote and are not analysed"""
    ME = meta(); X = pickle.load(open(PK, 'rb')); G = {}; [G.setdefault(o['fam'], []).append(o) for o in X if o['fam']]; g = np.random.default_rng(0); out = []; el = ch = iso = ns = 0
    for fam, T in sorted(G.items()):
        seen = set(); T = [o for o in T if not (o['id'] in ME and ((q := ME[o['id']][0]) in seen or seen.add(q)))]   # several stanzas of one song: keep one
        if len(T) < VOTES + 1: continue
        P = g.permutation(len(T)); ALL = T
        for grp in (range(CAP, len(P), CAP) if REST else (0,)):
            T = [ALL[i] for i in sorted(P[grp:grp + CAP])]; n = len(T); D = np.zeros((n, n)); M = {}
            if n < VOTES + 1: continue
            for a in range(n):
                for b in range(a + 1, n):
                    al, sc, k = pair(T[a], T[b]); M[a, b] = (al, k); M[b, a] = (al[:, ::-1], -k)
                    if len(al): i, j = al.T; D[a, b] = D[b, a] = (T[a]['x'][i] == T[b]['x'][j] + k).sum() / max(len(T[a]['x']), len(T[b]['x']))
            for b in range(n):
                O = [i for i in range(n) if i != b]; a = max(O, key=lambda i: sum(D[i, j] for j in O if j != i)); L = len(T[a]['x']); x = T[a]['x']; N = {a: x.copy()}
                for j in O + [b]:
                    if j == a or D[a, j] < MINSAME: continue
                    al, k = M[a, j]; N[j] = np.full(L, -99); N[j][al[:, 0]] = T[j]['x'][al[:, 1]] + k
                if b not in N or len(N) < VOTES + 1: continue
                y = N.pop(b); V = np.stack(list(N.values())); on = V >= 0; ref = x.copy(); cnt = on.sum(0); un = (np.where(on, V, x) == x).all(0)
                for t in np.flatnonzero(~un): v, c = np.unique(np.r_[V[on[:, t], t], x[t]], return_counts=True); ref[t] = v[c.argmax()]
                ok = un & (cnt >= VOTES) & (y >= 0) & (y < A); t = np.flatnonzero(ok & (y != ref)); d = max(N, key=lambda j: D[b, j]); cherry = all(D[d, j] < D[b, d] for j in N if j != d); k0 = lambda u, w: (u + w < 0) | (u + w >= L) | (y[np.clip(u + w, 0, L - 1)] == ref[np.clip(u + w, 0, L - 1)]); al = np.sort(M[a, b][0][:, 0]); gap = np.ones(L, bool); gap[al] = False; pos = np.full(L, -99); pos[M[a, b][0][:, 0]] = M[a, b][0][:, 1]
                R = NEAR; alone = np.array([all(k0(u, w) for w in range(-R, R + 1) if w) and not gap[max(0, u - R):u + R + 1].any() for u in t], bool); el += ok.sum(); ch += len(t); iso += alone.sum(); ns += M[a, b][1] != 0; yr = {j: ME.get(T[j]['id'], (0, 0))[1] for j in [b, *N]}
                out.append(dict(fam=fam, id=T[b]['id'], frame=T[a]['id'], fold=T[a]['fold'], x=ref, c=T[a]['c'], d=T[a]['d'], y=y, ok=ok, t=t, sis=(N[d] == ref)[t] & cherry, n=len(N) + 1, oral=T[b]['oral'], kind=T[b]['kind'], year=yr[b], late=yr[b] > 0 and all(0 < yr[j] < yr[b] for j in N), alone=alone, pos=pos, shift=M[a, b][1], same=float((y[ok] == ref[ok]).mean()) if ok.any() else 0.))
    pickle.dump(out, open(CP, 'wb')); print(len(out), 'tunes', len({o['fam'] for o in out}), 'families; eligible notes', int(el), 'changed', int(ch), 'share', round(ch / el, 3), 'isolated', int(iso), 'with a sister', int(sum(o['sis'].sum() for o in out)), 'transposed', int(ns))
def inserted(o, t, n=1):
    """does the tune have a further note, which the reference lacks, between the two neighbours before and the two after the n notes from t on?"""
    return bool((np.diff(o['pos'][max(0, t - 2):t + n + 2]) != 1).any())
def tables(fold):
    import torch; from model import Net; D = 'cuda'; net = Net(A, (8, 5, 4, 7), T=250, d=NETD, L=NETL, h=NETH, p=.15).to(D); net.load_state_dict(torch.load(os.path.join(W, f'net_{fold}{NT}.pt'), weights_only=True)); net.eval(); out = {}; n = 0
    for i, o in enumerate(pickle.load(open(CP, 'rb'))):
        if o['fold'] != fold or not len(o['t']): continue
        x = torch.tensor(o['x'], device=D, dtype=torch.long); c = torch.tensor(o['c'], device=D); T = len(x); t = torch.tensor(o['t'], device=D); m = len(t); Y = x.repeat(m * A, 1); Y[torch.arange(m * A), t.repeat_interleave(A)] = torch.arange(A, device=D).repeat(m); L = []
        with torch.no_grad():
            for k in range(0, len(Y), bs := max(64, 160000 // T)):
                y = Y[k:k + bs]
                with torch.autocast('cuda', torch.bfloat16): l = net(y, c.expand(len(y), -1, -1))
                L.append(l.gather(-1, y[..., None])[..., 0].double())
        l = torch.cat(L).view(m, A, T); j = torch.arange(T, device=D); q = torch.stack([(l * ((j >= t[:, None]) & (j <= t[:, None] + h))[:, None]).sum(-1).log_softmax(-1) for h in HOR], 1); out[i] = q.float().cpu().numpy(); n += m
    pickle.dump(out, open(os.path.join(W, f'cht{TAG}_{fold}.pkl'), 'wb')); print('fold', fold, len(out), 'tunes', n, 'changed notes')
def data():
    C = pickle.load(open(CP, 'rb')); T = {}; [T.update(pickle.load(open(f, 'rb'))) for f in glob.glob(os.path.join(W, f'cht{TAG}_[0-9].pkl'))]; X = pickle.load(open(PK, 'rb')); u = np.bincount(np.concatenate([o['x'] for o in X]), minlength=A) + .5; u = np.log(u / u.sum()); I = [i for i in range(len(C)) if i in T]
    q = np.concatenate([T[i] for i in I]).astype(float); q = np.logaddexp(q + np.log(.999), u + np.log(.001)); f = lambda k: np.concatenate([k(C[i]) for i in I])
    lk = os.path.join(W, 'leak.npy'); lk = np.load(lk) if not TAG and os.path.exists(lk) else np.full(len(C), np.nan)
    return dict(q=q, u=u, leak=np.concatenate([np.full(len(C[i]['t']), lk[i]) for i in I]), y=f(lambda o: o['y'][o['t']]), c=f(lambda o: o['x'][o['t']]), pv=f(lambda o: np.r_[-99, o['x']][o['t']]), nx=f(lambda o: np.r_[o['x'], -99][o['t'] + 1]), fam=f(lambda o: np.full(len(o['t']), o['fam'])), oral=f(lambda o: np.full(len(o['t']), o['oral'])), sis=f(lambda o: o['sis']), alone=f(lambda o: o['alone']), ins=f(lambda o: np.array([inserted(o, t) for t in o['t']], bool) if 'pos' in o else np.zeros(len(o['t']), bool)), late=f(lambda o: np.full(len(o['t']), o['late'])), vocal=f(lambda o: np.full(len(o['t']), o['kind'] == 'vocal')), last=f(lambda o: o['c'][o['t'], 2] // 2 == 1), same=f(lambda o: np.full(len(o['t']), o['same'])))
def design(d, cols, near=True, nb_=False):
    n = len(d['y']); F = [d['q'][:, HOR.index(h)] if h != 'u' else np.broadcast_to(d['u'], (n, A)) for h in cols]; iv = np.arange(A)[None] - d['c'][:, None]
    if near: F += [(iv == k) * 1. for k in range(-IV, IV + 1) if k]
    if nb_:
        for z in (d['pv'], d['nx']): w = np.arange(A)[None] - z[:, None]; F += [((w == k) & (z[:, None] >= 0)) * 1. for k in range(-IV, IV + 1)]   # free preference for the interval to the note before and after
    return np.stack(F, -1), np.where(iv == 0, -1e9, 0.)
def logit(F, off, y, w=None, p0=None, ridge=1e-3):
    """weighted conditional logit by Newton steps, double precision; F: n,A,K"""
    import torch; D = 'cuda' if torch.cuda.is_available() else 'cpu'; tt = lambda z: z if torch.is_tensor(z) else torch.as_tensor(np.ascontiguousarray(z), device=D, dtype=torch.float64); F, off = tt(F), tt(off); y = torch.as_tensor(y, device=D, dtype=torch.long); n, _, K = F.shape; w = torch.ones(n, device=D, dtype=torch.float64) if w is None else tt(w); p = torch.zeros(K, device=D, dtype=torch.float64) if p0 is None else tt(p0); Fy = F[torch.arange(n, device=D), y]
    def ll(p): e = F @ p + off; lz = e.logsumexp(1); return float((w * (Fy @ p - lz)).sum() - ridge * (p @ p) / 2), (e - lz[:, None]).exp()
    v, P = ll(p)
    for _ in range(60):
        m = torch.einsum('na,nak->nk', P, F); G_ = w @ (Fy - m) - ridge * p; Fw = (F * (P * w[:, None])[..., None]).reshape(-1, K); H = Fw.T @ F.reshape(-1, K) - (m * w[:, None]).T @ m + ridge * torch.eye(K, device=D, dtype=torch.float64); st = torch.linalg.solve(H, G_); a = 1.
        while a > 1e-6:
            v2, P2 = ll(p + a * st)
            if v2 >= v - 1e-9: break
            a /= 2
        p = p + a * st; done = abs(v2 - v) < 1e-7 * (1 + abs(v)); v, P = v2, P2
        if done: break
    return p.cpu().numpy(), v
def gpu(F, off):
    import torch; D = 'cuda' if torch.cuda.is_available() else 'cpu'; return torch.as_tensor(F.copy(), device=D, dtype=torch.float64), torch.as_tensor(off, device=D, dtype=torch.float64)
def fit(B=200):
    d = data(); g = np.random.default_rng(0); out = {}; k = len(d['y']); iso = d['alone']; sets = dict(isolated=iso, all=np.ones(k, bool), iso_oral=iso & d['oral'], iso_written=iso & ~d['oral'], iso_vocal=iso & d['vocal'], iso_instrumental=iso & ~d['vocal'], iso_sister=iso & d['sis'], iso_latest=iso & d['late'], iso_close=iso & (d['same'] > .85), iso_not_semitone=iso & (np.abs(d['y'] - d['c']) > 1), iso_not_last=iso & ~d['last'], iso_far=iso & (d['leak'] < .2), iso_whole=iso & ~d['ins'], iso_inserted=iso & d['ins'])
    if os.environ.get('T5_SETS'): sets = {k: v for k, v in sets.items() if k in os.environ['T5_SETS'].split(',')}
    for nm, s in sets.items():
        x = {a: b[s] if a != 'u' else b for a, b in d.items()}; _, f = np.unique(x['fam'], return_inverse=True); m = f.max() + 1 if len(f) else 0
        if m < 20 or (nm not in ('all', 'isolated') and (s.all() or (s == iso).all())): continue
        n = len(f); r = dict(notes=n, fams=int(m)); F, off = gpu(*design(x, [999, 0, 'u'])); p, v = logit(F, off, x['y']); Q = np.array([logit(F, off, x['y'], np.bincount(g.integers(m, size=m), minlength=m)[f].astype(float), p)[0][:3] for _ in range(B)]); ci = np.quantile(Q, [.025, .975], 0).T
        for j, a in enumerate(('whole', 'past', 'freq')): r[a] = float(p[j]); r[a + '_ci'] = ci[j].tolist()
        r['share'] = float(p[0] / (p[0] + p[1])); r['share_ci'] = np.quantile(Q[:, 0] / (Q[:, 0] + Q[:, 1]), [.025, .975]).tolist()
        def nl(cols): F_, o_ = design(x, cols); p_, _ = logit(F_, o_, x['y']); e = F_ @ p_ + o_; m_ = e.max(1, keepdims=True); return e[np.arange(n), x['y']] - m_[:, 0] - np.log(np.exp(e - m_).sum(1))
        l0 = nl(['u']); LH = np.stack([nl([h, 'u']) - l0 for h in HOR], 1); LB = nl([999, 0, 'u']) - l0; r['ll_near_only'] = float(l0.mean()); r['near'] = p[3:].tolist(); W_ = np.random.default_rng(1).multinomial(m, np.ones(m) / m, 2000); N_ = np.bincount(f, minlength=m); SH = np.stack([np.bincount(f, LH[:, j], m) for j in range(len(HOR))], 1); BH = (W_ @ SH) / (W_ @ N_)[:, None]
        r['gain'] = {str(h): float(LH[:, j].mean()) for j, h in enumerate(HOR)}; r['gain_ci'] = {str(h): np.quantile(BH[:, j], [.025, .975]).tolist() for j, h in enumerate(HOR)}; r['gain_both'] = float(LB.mean()); best = int(LH.mean(0).argmax()); r['best_h'] = HOR[best]; r['argmax'] = {str(h): float((BH.argmax(1) == j).mean()) for j, h in enumerate(HOR)}
        r['best_minus'] = {k: [float((LH[:, best] - LH[:, j]).mean()), *np.quantile(BH[:, best] - BH[:, j], [.025, .975]).tolist()] for k, j in (('past', 0), ('next1', 1), ('whole', len(HOR) - 1))}
        Z, o2 = design(x, [999, 0, 'u'], near=False); z = logit(Z, o2, x['y'])[0]; r['without_near'] = z.tolist(); F, off = gpu(*design(x, [999, 0, 'u'], nb_=True)); pn, vn = logit(F, off, x['y']); QN = np.array([logit(F, off, x['y'], np.bincount(g.integers(m, size=m), minlength=m)[f].astype(float), pn)[0][:3] for _ in range(min(B, 100))]); r['neighbours'] = dict(whole=float(pn[0]), whole_ci=np.quantile(QN[:, 0], [.025, .975]).tolist(), past=float(pn[1]), past_ci=np.quantile(QN[:, 1], [.025, .975]).tolist(), ll_gain=float((vn - logit(*design(x, ['u'], nb_=True), x['y'])[1]) / n)); r['cost'] = co = cost(x, f, m, g, 1000); out[nm] = r
        print(f"{nm}: {n} notes {m} families | whole {r['whole']:.2f} [{ci[0][0]:.2f}, {ci[0][1]:.2f}] past {r['past']:.2f} [{ci[1][0]:.2f}, {ci[1][1]:.2f}] freq {r['freq']:.2f} | gain past {r['gain']['0']:.3f} whole {r['gain']['999']:.3f} both {r['gain_both']:.3f} | no interval control: {z[0]:.2f} {z[1]:.2f} | with intervals to both neighbours: {r['neighbours']['whole']:.2f} [{r['neighbours']['whole_ci'][0]:.2f}, {r['neighbours']['whole_ci'][1]:.2f}] {r['neighbours']['past']:.2f} [{r['neighbours']['past_ci'][0]:.2f}, {r['neighbours']['past_ci'][1]:.2f}]\n   change of log p(tune) per changed note: " + ', '.join(f'{k} {co[k][0]:.2f} [{co[k][1]:.2f}, {co[k][2]:.2f}]' for k in ('human', 'whole', 'past', 'freq', 'whole_minus_past_ll')), flush=True)
    json.dump(out, open(os.path.join(W, f'choice{TAG}.json'), 'w'), indent=1); z = out['isolated']; print('gain by horizon', {h: round(v, 3) for h, v in z['gain'].items()}, 'best', z['best_h'], 'against', {k: [round(q, 3) for q in v] for k, v in z['best_minus'].items()}, 'share of bootstrap samples with the best horizon', z['argmax'])
def cost(x, f, m, g, B):
    """mean change of log p(tune) per changed note, for the singers of the corpus and for three simulated ones that change the same notes with the same free preference for near pitches"""
    n = len(x['y']); i = np.arange(n); lw = x['q'][:, HOR.index(999)]; c0 = lw[i, x['c']]; R = dict(human=lw[i, x['y']] - c0); near, off = design(x, [])
    for nm, lp in (('whole', lw), ('past', x['q'][:, 0]), ('freq', np.broadcast_to(x['u'], (n, A)))): k, _ = logit(near, off + lp, x['y']); e = near @ k + off + lp; P = np.exp(e - e.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); R[nm] = (P * lw).sum(1) - c0; R['ll_' + nm] = np.log(P[i, x['y']])
    S = {k: np.bincount(f, v, m) for k, v in R.items()}; N = np.bincount(f, minlength=m); W_ = g.multinomial(m, np.ones(m) / m, B); D = W_ @ N; o = {k: [float(v.mean()), *np.quantile((W_ @ S[k]) / D, [.025, .975]).tolist()] for k, v in R.items()}; d = (W_ @ (S['ll_whole'] - S['ll_past'])) / D; o['whole_minus_past_ll'] = [float((R['ll_whole'] - R['ll_past']).mean()), *np.quantile(d, [.025, .975]).tolist()]; return o
def oracle():
    import synth as Y; out = {}
    for i, o in enumerate(pickle.load(open(CP, 'rb'))):
        if not len(o['t']): continue
        Y.T = len(o['x']); f, w = Y.exact(o['x'][None] - 14)[2:4]; q = np.full((len(o['t']), len(HOR), A), 1e-30); q[:, :, 14:26] = (f[0] / f[0].sum(1, keepdims=True))[o['t']][:, None]; q[:, 0, 14:26] = (w[0] / w[0].sum(1, keepdims=True))[o['t']]; out[i] = np.log(q)   # only k = 0 and the whole tune are exact here
    pickle.dump(out, open(os.path.join(W, f'cht{TAG}_0.pkl'), 'wb'))
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; cons() if c == 'cons' else tables(int(a[0])) if c == 'tables' else oracle() if c == 'oracle' else fit(int(a[0]) if a else 200)
