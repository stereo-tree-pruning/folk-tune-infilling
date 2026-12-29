"""The choice analysis for other traditions, on scale degrees only (12 pitch classes relative to the tonic; no rhythm, no octave).
Corpora: en, 4,125 English ballad tunes and jp, 5,937 Japanese folk songs of Savage et al. 2022 (github.com/pesavage/melodic-evolution, MIT licence); nl, the Dutch tunes of the main analysis reduced to the same representation.
usage: xtrad.py prep en|jp|nl | semi CORPUS whole|past|half|none | net CORPUS FOLD | cons SET | tables SET FOLD | ngram SET FOLD | fit SET [B] [ng]       SET = corpus or corpus_mode; files in results/x_SET
Settings were fixed before the first run: identity of two tunes = matches / longer length after Needleman-Wunsch (match 1, mismatch -.5, gap -.6); threshold = 99.9% quantile of the identity of a tune with
another tune played backwards; families = average-linkage clusters at that threshold with at least 4 tunes (en: within one Child number; nl: the families of the collection), at most 12 tunes each."""
import sys, os, json, pickle, numpy as np, numba as nb
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, '..', 'results'); A = 12; FOLDS = 5; CAP = 12; VOTES = 3; NEAR = 2; MINSAME = .5; HOR = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 999]; SYM = {c: i for i, c in enumerate('CdDeEFgGaAbB')}
P = lambda s, f: os.path.join(RES, 'x_' + s, f)
from align import _nw
@nb.njit(cache=True)
def score(x, y):
    S = np.empty((len(x), len(y)))
    for i in range(len(x)):
        for j in range(len(y)): S[i, j] = 1. if x[i] == y[j] else -.5
    return S
@nb.njit(cache=True)
def ident(x, y):
    a, _ = _nw(score(x, y), -.6); return 0. if not len(a) else sum([1 for i in range(len(a)) if x[a[i, 0]] == y[a[i, 1]]]) / max(len(x), len(y))
@nb.njit(parallel=True, cache=True)
def idents(X, o, I, J, rev):
    r = np.zeros(len(I))
    for k in nb.prange(len(I)):
        x, y = X[o[I[k]]:o[I[k] + 1]], X[o[J[k]]:o[J[k] + 1]]
        if min(len(x), len(y)) * 2 >= max(len(x), len(y)): r[k] = ident(x, y[::-1].copy() if rev else y)
    return r
def flat(T): return np.concatenate([o['x'] for o in T]).astype(np.int64), np.r_[0, np.cumsum([len(o['x']) for o in T])]
def prep(c):
    from scipy.cluster.hierarchy import linkage, fcluster; nb.set_num_threads(8); os.makedirs(P(c, ''), exist_ok=True); g = np.random.default_rng(0)
    if c == 'nl': T = [dict(id=o['id'], x=(o['x'] - 14) % 12, grp=o['fam'], fam=o['fam'], fold=o['fold'] % FOLDS) for o in pickle.load(open(os.path.join(RES, 'tunes.pkl'), 'rb'))]; X, off = flat(T)
    else:
        import openpyxl, warnings; warnings.filterwarnings('ignore'); R = list(openpyxl.load_workbook(os.path.join(H, '..', 'code_refs', 'pesavage__melodic-evolution', 'data', 'MelodicEvoSeqFullSongs.xlsx'), read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True)); ix = {n: i for i, n in enumerate(R[0]) if n}; T = []; n = 0
        for r in R[1:]:
            if r[ix['Language']] != dict(en='English', jp='Japanese')[c]: continue
            n += 1; q = r[ix['Full note sequence (unaligned)']] or ''
            if 12 <= len(q) <= 250 and set(q) <= set(SYM): T.append(dict(id=str(r[ix['Overall ID No.']]), x=np.array([SYM[z] for z in q], np.int64), grp=str(r[ix['Child Ballad no./NHK Volume no.']]).replace('App', '') if c == 'en' else ''))
        print(c, 'tunes', n, 'kept', len(T)); X, off = flat(T)
    n = len(T); I = g.integers(n, size=40000); J = g.integers(n, size=40000); L = np.diff(off); ok = (I != J) & (np.minimum(L[I], L[J]) * 2 >= np.maximum(L[I], L[J])); nul = idents(X, off, I[ok], J[ok], True); thr = float(np.quantile(nul, .999)); fwd = idents(X, off, I[ok], J[ok], False); print('null identity: median', round(float(np.median(nul)), 3), 'threshold (99.9%)', round(thr, 3), '| random pairs above it', round(float((fwd >= thr).mean()), 4), flush=True)
    if c == 'nl': E = np.zeros((0, 2), np.int64); l = np.load(os.path.join(RES, 'links.npy')); E = l
    else:
        E = []; F = np.full(n, -1); nf = 0; key = np.array([o['grp'] for o in T])
        for a in range(0, n, 400):   # all pairs, in blocks: links between related tunes
            i, j = np.meshgrid(np.arange(a, min(n, a + 400)), np.arange(n), indexing='ij'); m = j > i; i, j = i[m], j[m]; r = idents(X, off, i, j, False); k = r >= thr; E.append(np.c_[i[k], j[k]])
        E = np.concatenate(E)
        for u in np.unique(key):
            m = np.flatnonzero(key == u)
            if len(m) < 2: F[m] = np.arange(nf, nf + len(m)); nf += len(m); continue
            i, j = np.triu_indices(len(m), 1); z = fcluster(linkage(1 - idents(X, off, m[i], m[j], False), 'average'), 1 - thr, 'distance') - 1; F[m] = nf + z; nf += z.max() + 1
        unit = key if c == 'en' else F.astype(str); U = np.unique(unit); fo = dict(zip(U, g.permutation(len(U)) % FOLDS))
        for i, o in enumerate(T): o['fam'] = f'{c}{F[i]}'; o['fold'] = int(fo[unit[i]])
    sz = {}; [sz.__setitem__(o['fam'], sz.get(o['fam'], 0) + 1) for o in T if o['fam']]; big = [v for v in sz.values() if v >= 4]; print('families of 4 or more', len(big), 'tunes', sum(big), 'links', len(E), 'folds', np.bincount([o['fold'] for o in T])); pickle.dump(T, open(P(c, 'tunes.pkl'), 'wb')); np.save(P(c, 'links.npy'), E); json.dump(dict(tunes=n, notes=int(off[-1]), median=float(np.median(L)), threshold=thr, null_median=float(np.median(nul)), random_above=float((fwd >= thr).mean()), families=len(big), family_tunes=int(sum(big))), open(P(c, 'prep.json'), 'w'))
def split(c, fold):
    T = pickle.load(open(P(c, 'tunes.pkl'), 'rb')); sz = {}; [sz.__setitem__(o['fam'], sz.get(o['fam'], 0) + 1) for o in T if o['fam']]; key = [o['fold'] == fold and sz.get(o['fam'], 0) >= 4 for o in T]; bad = {int(q) for l in np.load(P(c, 'links.npy')) for p, q in (l, l[::-1]) if key[p]}; tr = [o for i, o in enumerate(T) if o['fold'] != fold and i not in bad]; va = tr[::20]; tr = [o for i, o in enumerate(tr) if i % 20]; f = {o['fam'] for o in va if o['fam']}; return [o for o in tr if o['fam'] not in f], va, len(bad)
def net(c, fold):
    import torch; from model import Net, train, nll; torch.manual_seed(fold); g = np.random.default_rng(fold); D = 'cuda'; tr, va, b = split(c, fold)
    def pad(B): x = np.full((len(B), max(len(o['x']) for o in B)), -1); [x.__setitem__((i, slice(0, len(o['x']))), o['x']) for i, o in enumerate(B)]; return torch.tensor(x, dtype=torch.long, device=D), None
    m = Net(A, (), T=250, d=64, L=2, h=4, p=.15).to(D); V = [pad(va[i:i + 64]) for i in range(0, len(va), 64)]
    @torch.no_grad()
    def val(): m.eval(); r = [nll(m, *b) for b in V]; m.train(); return sum(l.sum().item() for l, _ in r) / sum(k.sum().item() for _, k in r)
    e = train(m, lambda: pad([tr[i] for i in g.integers(len(tr), size=64)]), 3000, 1e-3, 300, val); torch.save(m.state_dict(), P(c, f'net_{fold}.pt')); print(c, 'fold', fold, 'train', len(tr), 'linked, left out', b, 'validation loss', round(e, 4)); json.dump(dict(loss=e, train=len(tr), linked=b), open(P(c, f'net_{fold}.json'), 'w'))
def load(c, fold): import torch; from model import Net; m = Net(A, (), T=250, d=64, L=2, h=4, p=.15).cuda(); m.load_state_dict(torch.load(P(c, f'net_{fold}.pt'), weights_only=True)); return m.eval()
def logp(m, x, t):
    """log-probabilities of every note of the tune with note t replaced by every pitch class: len(t), A, T"""
    import torch; x = torch.tensor(x, device='cuda', dtype=torch.long); T = len(x); n = len(t); Y = x.repeat(n * A, 1); Y[torch.arange(n * A), torch.tensor(t, device='cuda').repeat_interleave(A)] = torch.arange(A, device='cuda').repeat(n); L = []
    with torch.no_grad():
        for k in range(0, len(Y), 2048):
            with torch.autocast('cuda', torch.bfloat16): L.append(m(Y[k:k + 2048]).gather(-1, Y[k:k + 2048][..., None])[..., 0].double())
    return torch.cat(L).view(n, A, T)
def ahead(l, t):
    import torch; j = torch.arange(l.shape[-1], device=l.device); t = torch.tensor(t, device=l.device); return torch.stack([(l * ((j >= t[:, None]) & (j <= t[:, None] + h))[:, None]).sum(-1).log_softmax(-1) for h in HOR], 1).cpu().numpy()
def semi(c, mode, rate=.04):
    """as semi.py: real tunes as ancestors, real family sizes, random binary trees, 4% changed notes per branch, a singer with a known context who uses the network of another fold; 2% of the notes are lost"""
    s = f'{c}_{mode}'; os.makedirs(P(s, ''), exist_ok=True); T = pickle.load(open(P(c, 'tunes.pkl'), 'rb')); g = np.random.default_rng(11); G = {}; [G.setdefault(o['fam'], []).append(o) for o in T if o['fam']]; G = {f: t for f, t in sorted(G.items()) if len(t) >= 4}; d = np.abs(np.arange(A)[:, None] - np.arange(A)[None]); K = -np.minimum(d, 12 - d) / 4.; np.fill_diagonal(K, -1e9); nets = {k: load(c, k) for k in range(FOLDS)}; out = []; u = np.bincount(np.concatenate([o['x'] for o in T]), minlength=A) + .5; u = np.log(u / u.sum())   # none: pitch frequency and distance only
    def child(x, m):
        t = np.flatnonzero(g.random(len(x)) < rate); x = x.copy()
        if len(t): q = ahead(logp(m, x, t), t); q = np.broadcast_to(u, (len(t), A)) if mode == 'none' else np.where(g.random(len(t))[:, None] < dict(whole=1, past=0, half=.5)[mode], q[:, -1], q[:, 0]); x[t] = (q + K[x[t]] + g.gumbel(size=q.shape)).argmax(1)
        k = g.random(len(x)) > .02; k[0] = True; return x[k]
    for f, t in G.items():
        m = nets[(t[0]['fold'] + 1) % FOLDS]; L = np.array([len(o['x']) for o in t]); lv = [t[int(np.abs(L - np.median(L)).argmin())]['x']]
        while len(lv) < min(CAP, len(t)): p = lv.pop(g.integers(len(lv))); lv += [child(p, m), child(p, m)]
        out += [dict(id=f'{f}_{i}', x=x, fam=f, fold=t[0]['fold']) for i, x in enumerate(lv)]
    pickle.dump(out, open(P(s, 'tunes.pkl'), 'wb')); print(s, len(out), 'tunes in', len(G), 'families')
def cons(s):
    """as choice.py cons, without rhythm and without transposition"""
    T = pickle.load(open(P(s, 'tunes.pkl'), 'rb')); G = {}; [G.setdefault(o['fam'], []).append(o) for o in T if o['fam']]; g = np.random.default_rng(0); out = []; el = ch = iso = 0
    for fam, t in sorted(G.items()):
        if len(t) < VOTES + 1: continue
        t = [t[i] for i in sorted(g.permutation(len(t))[:CAP])]; n = len(t); D = np.zeros((n, n)); M = {}
        for a in range(n):
            for b in range(a + 1, n): al = _nw(score(t[a]['x'], t[b]['x']), -.6)[0]; M[a, b] = al; M[b, a] = al[:, ::-1]; D[a, b] = D[b, a] = (t[a]['x'][al[:, 0]] == t[b]['x'][al[:, 1]]).sum() / max(len(t[a]['x']), len(t[b]['x']))
        for b in range(n):
            O = [i for i in range(n) if i != b]; a = max(O, key=lambda i: sum(D[i, j] for j in O if j != i)); x = t[a]['x']; L = len(x); N = {a: x.copy()}
            for j in O + [b]:
                if j == a or D[a, j] < MINSAME: continue
                al = M[a, j]; N[j] = np.full(L, -99); N[j][al[:, 0]] = t[j]['x'][al[:, 1]]
            if b not in N or len(N) < VOTES + 1: continue
            y = N.pop(b); V = np.stack(list(N.values())); on = V >= 0; ref = x.copy(); un = (np.where(on, V, x) == x).all(0)
            for i in np.flatnonzero(~un): v, c = np.unique(np.r_[V[on[:, i], i], x[i]], return_counts=True); ref[i] = v[c.argmax()]
            ok = un & (on.sum(0) >= VOTES) & (y >= 0); c = np.flatnonzero(ok & (y != ref)); al = np.sort(M[a, b][:, 0]); gap = np.ones(L, bool); gap[al] = False; k0 = lambda u, w: (u + w < 0) | (u + w >= L) | (y[np.clip(u + w, 0, L - 1)] == ref[np.clip(u + w, 0, L - 1)])
            ins = np.zeros(L + 1, bool); d = np.diff(M[a, b][np.argsort(M[a, b][:, 0])], axis=0); q = M[a, b][np.argsort(M[a, b][:, 0])][:-1][(d[:, 0] == 1) & (d[:, 1] > 1), 0]; ins[q] = True   # a note of the variant between two aligned notes of the frame
            alone = np.array([all(k0(u, w) for w in range(-NEAR, NEAR + 1) if w) and not gap[max(0, u - NEAR):u + NEAR + 1].any() for u in c], bool); tight = np.array([not ins[max(0, u - NEAR):u + NEAR].any() for u in c], bool); el += ok.sum(); ch += len(c); iso += alone.sum(); out.append(dict(fam=fam, fold=t[a]['fold'], x=ref, y=y, t=c, alone=alone, tight=tight, same=float((y[ok] == ref[ok]).mean()) if ok.any() else 0.))
    pickle.dump(out, open(P(s, 'chg.pkl'), 'wb')); r = dict(tunes=len(out), families=len({o['fam'] for o in out}), eligible=int(el), changed=int(ch), isolated=int(iso)); json.dump(r, open(P(s, 'cons.json'), 'w')); print(s, r)
def tables(s, fold, ng=False):
    c = s.split('_')[0]; out = {}; C = pickle.load(open(P(s, 'chg.pkl'), 'rb'))
    if ng: import ngram as N; N.A = A; m = N.Markov(split(c, fold)[0])
    else: m = load(c, fold)
    for i, o in enumerate(C):
        if o['fold'] == fold and len(o['t']): out[i] = (np.stack([m.table(o['x'], int(t)) for t in o['t']]) if ng else ahead(logp(m, o['x'], o['t']), o['t'])).astype(np.float32)
    pickle.dump(out, open(P(s, f'{"chn" if ng else "cht"}_{fold}.pkl'), 'wb'))
def fit(s, B=200, ng=False):
    from choice import logit, gpu; C = pickle.load(open(P(s, 'chg.pkl'), 'rb')); T = {}; [T.update(pickle.load(open(P(s, f'{"chn" if ng else "cht"}_{k}.pkl'), 'rb'))) for k in range(FOLDS)]; X = pickle.load(open(P(s.split('_')[0], 'tunes.pkl'), 'rb')); u = np.bincount(np.concatenate([o['x'] for o in X]), minlength=A) + .5; u = np.log(u / u.sum()); I = [i for i in range(len(C)) if i in T]; f_ = lambda k: np.concatenate([k(C[i]) for i in I]); g = np.random.default_rng(0)
    q = np.concatenate([T[i] for i in I]).astype(float); q = np.logaddexp(q + np.log(.999), u + np.log(.001)); y = f_(lambda o: o['y'][o['t']]); c = f_(lambda o: o['x'][o['t']]); fam = f_(lambda o: np.full(len(o['t']), o['fam'])); al = f_(lambda o: o['alone']); ti = f_(lambda o: o['tight']); out = {}
    for nm, k in dict(isolated=al, all=np.ones(len(y), bool), isolated_tight=al & ti).items():
        Q, Y, c0 = q[k], y[k], c[k]; f = np.unique(fam[k], return_inverse=True)[1]; m = f.max() + 1; n = len(Y); iv = (np.arange(A)[None] - c0[:, None]) % 12; near = [(iv == j) * 1. for j in range(1, 12)]; off = np.where(iv == 0, -1e9, 0.); U = np.broadcast_to(u, (n, A)); F, o = gpu(np.stack([Q[:, -1], Q[:, 0], U, *near], -1), off); p, v = logit(F, o, Y); W = [np.bincount(g.integers(m, size=m), minlength=m)[f].astype(float) for _ in range(B)]; R = np.array([logit(F, o, Y, w, p)[0][:3] for w in W]); ci = np.quantile(R, [.025, .975], 0).T
        def nl(cols): F_ = np.stack([*cols, U, *near], -1); p_, _ = logit(F_, off, Y); e = F_ @ p_ + off; z = e.max(1, keepdims=True); return e[np.arange(n), Y] - z[:, 0] - np.log(np.exp(e - z).sum(1))
        l0 = nl([]); L = np.stack([nl([Q[:, j]]) - l0 for j in range(len(HOR))], 1); b = int(L.mean(0).argmax()); Z = g.multinomial(m, np.ones(m) / m, 2000); S = np.stack([np.bincount(f, L[:, j], m) for j in range(len(HOR))], 1); BH = (Z @ S) / (Z @ np.bincount(f, minlength=m))[:, None]; dif = lambda j: [float((L[:, b] - L[:, j]).mean()), *np.quantile(BH[:, b] - BH[:, j], [.025, .975]).tolist()]; wp = [float((L[:, -1] - L[:, 0]).mean()), *np.quantile(BH[:, -1] - BH[:, 0], [.025, .975]).tolist()]
        out[nm] = dict(notes=n, fams=int(m), whole=float(p[0]), whole_ci=ci[0].tolist(), past=float(p[1]), past_ci=ci[1].tolist(), freq=float(p[2]), freq_ci=ci[2].tolist(), above=float((R[:, 0] > R[:, 1]).mean()), gain={str(h): float(L[:, j].mean()) for j, h in enumerate(HOR)}, best=HOR[b], best_minus_past=dif(0), best_minus_whole=dif(len(HOR) - 1), whole_minus_past=wp); r = out[nm]; print(f"{s}{' markov' if ng else ''} {nm}: {n} notes {m} fam | w {r['whole']:.2f} [{ci[0][0]:.2f}, {ci[0][1]:.2f}] b {r['past']:.2f} [{ci[1][0]:.2f}, {ci[1][1]:.2f}] u {r['freq']:.2f} | gain past {r['gain']['0']:.3f} whole {r['gain']['999']:.3f} diff {wp[0]:.3f} [{wp[1]:.3f}, {wp[2]:.3f}] best k {r['best']} {r['gain'][str(r['best'])]:.3f}", flush=True)
    json.dump(out, open(P(s, 'choice_ng.json' if ng else 'choice.json'), 'w'), indent=1)
if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    if c == 'prep': prep(a[0])
    if c == 'net': [net(a[0], int(k)) for k in a[1].split(',')]
    if c == 'semi': semi(*a)
    if c == 'cons': cons(a[0])
    if c in ('tables', 'ngram'): [tables(a[0], int(k), c == 'ngram') for k in a[1].split(',')]
    if c == 'fit': fit(a[0], int(a[1]) if len(a) > 1 else 200, len(a) > 2)
