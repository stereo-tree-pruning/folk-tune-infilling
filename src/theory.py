"""Exact check of the proposition by enumeration of all tunes of a small random source. usage: theory.py [cases]
(a) refilling a note from p(x_t | all other notes) leaves p unchanged, so log p(tune) has the same mean before and after
(b) refilling it from p(x_t | notes before) lowers E log p(tune) by I + L, I = I(X_t; X_>t | X_<t) = E[v_t] (predictive information), L = the conditional lautum information >= 0
(c) after (b) the law of the tune differs from p by KL(p || new) >= ... and equals p exactly when I = 0"""
import sys, itertools, numpy as np
def case(g, A, T, flat):
    X = np.array(list(itertools.product(range(A), repeat=T)))
    if flat: K = 2; P0 = g.dirichlet(np.ones(K)); P = g.dirichlet(np.ones(K) * .4, K); E = g.dirichlet(np.ones(A) * .6, K); f = P0 * E[:, X[:, 0]].T; 
    if flat:
        for t in range(1, T): f = (f @ P) * E[:, X[:, t]].T
        p = f.sum(1)
    else: p = g.dirichlet(np.ones(len(X)) * .3) + 1e-9
    p = (p / p.sum()).reshape((A,) * T); out = []
    for t in range(T):
        rest = p.sum(t, keepdims=True); whole = p / rest; pre = p.sum(tuple(range(t + 1, T)), keepdims=True); past = pre / pre.sum(t, keepdims=True)
        nw, np_ = rest * whole, rest * past; L = np.log(p); a = (nw * L).sum() - (p * L).sum(); b = (np_ * L).sum() - (p * L).sum()
        post = rest / rest.sum(tuple(range(t + 1, T)), keepdims=True)                                 # p(x_>t | x_<t)
        cond = p / pre                                                                               # p(x_>t | x_<=t)
        I = (p * np.log(cond / post)).sum(); La = (pre * post * np.log(post / cond)).sum(); v = (p * (np.log(whole) - np.log(past))).sum(); out.append([abs(a), abs(b + I + La), abs(I - v), I, La, abs(nw - p).max(), abs(np_ - p).max()])
    return np.array(out)
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300; g = np.random.default_rng(0); R = np.concatenate([case(g, int(g.integers(2, 5)), int(g.integers(2, 6)), k % 2 == 0) for k in range(n)])
    print(len(R), 'positions in', n, 'random sources'); print('largest error: (a)', R[:, 0].max(), '(b)', R[:, 1].max(), 'E v = I', R[:, 2].max()); print('smallest I, L', R[:, 3].min(), R[:, 4].min(), '| law after whole-tune refill differs by', R[:, 5].max()); assert R[:, [0, 1, 2, 5]].max() < 1e-10 and R[:, 3:5].min() > -1e-12
