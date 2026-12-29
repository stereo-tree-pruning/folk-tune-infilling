"""Tell infilling from continuation when the true probabilities are known, without data or a network.

Tunes come from a small hidden Markov source. One note of each tune is replaced, either from p(note | all other notes)
or from p(note | notes before it). A conditional logit then recovers how strongly the new notes follow either distribution.
"""
import numpy as np
from scipy.optimize import minimize

A, T, K, N = 6, 12, 4, 4000                             # pitches, notes, hidden states, tunes
g = np.random.default_rng(1); start = g.dirichlet(np.ones(K)); move = g.dirichlet(np.full(K, .25), K); emit = g.dirichlet(np.full(A, .3), K)
draw = lambda p: (p.cumsum(1) > g.random((len(p), 1))).argmax(1)
z = draw(np.tile(start, (N, 1))); X = np.zeros((N, T), int)
for t in range(T): X[:, t] = draw(emit[z]); z = draw(move[z])

t = g.integers(1, T - 1, N); n = np.arange(N)           # the note that is replaced
f = np.tile(start, (N, 1)); F = np.zeros((T, N, K)); b = np.ones((N, K)); G = np.zeros((T, N, K))
for s in range(T): F[s] = f; f = (f * emit[:, X[:, s]].T); f = f / f.sum(1, keepdims=True) @ move                     # states given the notes before
for s in range(T - 1, -1, -1): G[s] = b; b = (b * emit[:, X[:, s]].T) @ move.T; b /= b.sum(1, keepdims=True)        # notes after, given the state
past = F[t, n] @ emit; whole = (F[t, n] * G[t, n]) @ emit; norm = lambda p: p / p.sum(1, keepdims=True); past, whole = norm(past), norm(whole)

old = X[n, t]; other = np.ones((N, A), bool); other[n, old] = False
print(f"{'singers use':22}{'weight of the whole tune':>26}{'weight of the past':>20}")
for name, p in (('the whole tune', whole), ('only the notes before', past)):
    new = draw(norm(p * other)); lw, lp = np.log(whole + 1e-12), np.log(past + 1e-12)
    def loss(v): u = np.where(other, v[0] * lw + v[1] * lp, -np.inf); m = u.max(1); return -(u[n, new] - m - np.log(np.exp(u - m[:, None]).sum(1))).mean()
    w = minimize(loss, [.5, .5], method='Nelder-Mead').x; print(f'{name:22}{w[0]:26.2f}{w[1]:20.2f}')
