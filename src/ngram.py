"""The same analysis with a model of another kind: a variable-order Markov model of the pitches, without rhythm. usage: ngram.py tables FOLD | loss FOLD
Contexts of up to ORDER = 5 notes, Witten-Bell interpolation down to the uniform distribution, trained on exactly the tunes that train the network of the fold (exp.py train).
tables: log p(y | notes before, next k notes) by substitution, in the format of choice.py (T5_TAG=_ng). The order was fixed before the first run."""
import sys, os, pickle, collections, numpy as np; from exp import W, PK, A
from choice import HOR
ORDER = 5; TAG = '_ng'
def split(fold):
    """training and validation tunes as in exp.py train"""
    X = pickle.load(open(PK, 'rb')); NF = collections.Counter(o['fam'] for o in X if o['fam']); key = [o['fold'] == fold and NF.get(o['fam'], 0) >= 4 for o in X]; bad = {int(q) for l in np.load(os.path.join(W, 'links.npy')) for p, q in (l, l[::-1]) if key[p]}; tr = [o for i, o in enumerate(X) if o['fold'] != fold and i not in bad]; va = tr[::20]; tr = [o for i, o in enumerate(tr) if i % 20]; fams = {o['fam'] for o in va if o['fam']}; return [o for o in tr if o['fam'] not in fams], va
class Markov:
    def __init__(s, T):
        s.n = [{} for _ in range(ORDER + 1)]
        for o in T:
            x = (A,) * ORDER + tuple(int(v) for v in o['x'])
            for t in range(ORDER, len(x)):
                for k in range(ORDER + 1): c = s.n[k].setdefault(x[t - k:t], {}); c[x[t]] = c.get(x[t], 0) + 1
        s.memo = {}
    def dist(s, ctx):
        """distribution of the next note; ctx: the ORDER notes before it"""
        if ctx in s.memo: return s.memo[ctx]
        p = np.full(A, 1. / A)
        for k in range(ORDER + 1):
            c = s.n[k].get(ctx[ORDER - k:])
            if c is None: break
            n = np.zeros(A); n[list(c)] = list(c.values()); p = (n + len(c) * p) / (n.sum() + len(c))
        s.memo[ctx] = p; return p
    def loss(s, V): l = [-np.log(s.dist(x[t - ORDER:t])[x[t]]) for o in V for x in [(A,) * ORDER + tuple(int(v) for v in o['x'])] for t in range(ORDER, len(x))]; return float(np.mean(l))
    def table(s, x, t):
        x = [A] * ORDER + [int(v) for v in x]; t += ORDER; L = np.zeros((ORDER + 1, A)); L[0] = np.log(s.dist(tuple(x[t - ORDER:t])))
        for y in range(A):
            z = x[:t] + [y] + x[t + 1:t + 1 + ORDER]
            for j in range(1, ORDER + 1): L[j, y] = np.log(s.dist(tuple(z[t + j - ORDER:t + j]))[z[t + j]]) if t + j < len(z) else 0.
        L = L.cumsum(0); q = np.stack([L[min(h, ORDER)] for h in HOR]); return q - np.logaddexp.reduce(q, 1, keepdims=True)
if __name__ == '__main__':
    fold = int(sys.argv[2]); tr, va = split(fold); M = Markov(tr); print('fold', fold, 'ng val nll', round(M.loss(va), 4), 'train', len(tr), flush=True)
    if sys.argv[1] == 'tables':
        out = {i: np.stack([M.table(o['x'], int(t)) for t in o['t']]).astype(np.float32) for i, o in enumerate(pickle.load(open(os.path.join(W, 'chg.pkl'), 'rb'))) if o['fold'] == fold and len(o['t'])}; assert all(abs(np.exp(v.astype(float)).sum(-1) - 1).max() < 1e-4 for v in out.values()); pickle.dump(out, open(os.path.join(W, f'cht{TAG}_{fold}.pkl'), 'wb')); print('fold', fold, len(out), 'tunes', sum(len(v) for v in out.values()), 'changed notes', flush=True)
