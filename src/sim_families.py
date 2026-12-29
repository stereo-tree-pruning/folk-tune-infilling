"""Synthetic tune families with a known way of transmission, in the format of exp.py prep. usage: sim_families.py whole|past OUTDIR
Root tunes come from a hidden Markov source. Every variant is an independent copy of the root: a note is forgotten with probability .3 and filled in
from the posterior given the whole tune (whole) or given the earlier notes (past); 3% of the notes are dropped and their duration goes to the note before."""
import sys, os, pickle, zlib, numpy as np, synth as Y
mode, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); g = np.random.default_rng(5); Y.g = g; NF, V, T = 700, 4, Y.T; X = Y.sample(NF * 6); O = []
from exp import feats
RH = [[1, 1, 1, 1], [2, 1, 1], [1.5, .5, 1, 1], [1, .5, .5, 2], [3, 1]]
def rhythm(n):
    d = []; 
    while len(d) < n: d += RH[g.integers(len(RH))]
    return np.array(d[:n], float)
def tune(x, d, name, fam):
    on = np.r_[0, np.cumsum(d)[:-1]]; N = [(0, 0, on[i], d[i], on[i] % 4, 4, int(on[i] // 16)) for i in range(len(x))]; O.append(dict(id=name, x=x.astype(np.int64) + 14, c=feats(N), on=on, d=d, ph=np.array([n[6] for n in N]), fam=fam, oral=True, kind='sim', src='', fold=zlib.crc32((fam or name).encode()) % 10))
s, r, f, w = Y.exact(X[:NF]); F = f if mode == 'whole' else w
for i in range(NF):
    d = rhythm(T)
    for v in range(V):
        x = X[i].copy(); lost = g.random(T) < .3; x[lost] = [g.choice(Y.A, p=F[i, t] / F[i, t].sum()) for t in np.flatnonzero(lost)]; e = d.copy(); keep = np.r_[True, g.random(T - 1) > .03]
        for t in np.flatnonzero(~keep): e[np.flatnonzero(keep[:t])[-1]] += e[t]
        tune(x[keep], e[keep], f'f{i}v{v}', f'f{i}')
for i in range(NF, len(X)): tune(X[i], rhythm(T), f's{i}', '')
pickle.dump(O, open(os.path.join(out, 'tunes.pkl'), 'wb')); print(mode, len(O), 'tunes', NF, 'families')
