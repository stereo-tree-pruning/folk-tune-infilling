"""Check on a source with known probabilities. Hidden Markov source with sticky states: s, r exact by the forward algorithm; a transformer is trained on samples only.
Then transmission: every note is forgotten with probability eps and filled in (a) from the whole tune, (b) from the past only; how do the two coefficients come out?"""
import sys, json, numpy as np, torch, time; from model import *
seed = int(sys.argv[1]) if __name__ == '__main__' and len(sys.argv) > 1 else 0; g = np.random.default_rng(seed); torch.manual_seed(seed); D = 'cuda'; K, A, T = 6, 12, 40
P = g.dirichlet(np.ones(K) * .3, K) * .4 + np.eye(K) * .6; E = g.dirichlet(np.ones(A) * .25, K); p0 = np.ones(K) / K
def sample(n):
    z = np.array([g.choice(K, p=p0) for _ in range(n)]); X = np.zeros((n, T), np.int64); CP, CE = P.cumsum(1), E.cumsum(1)
    for t in range(T):
        if t: z = (g.random(n)[:, None] > CP[z]).sum(1).clip(0, K - 1)
        X[:, t] = (g.random(n)[:, None] > CE[z]).sum(1).clip(0, A - 1)
    return X
def exact(X):
    n = len(X); a = np.tile(p0, (n, 1)); s = np.zeros((n, T)); pre = np.zeros((n, T, K)); b = np.ones((n, T, K))
    for t in range(T):
        if t: a = a @ P
        pre[:, t] = a; a = a * E[:, X[:, t]].T; c = a.sum(1, keepdims=True); s[:, t] = -np.log(c[:, 0]); a = a / c
    for t in range(T - 2, -1, -1): b[:, t] = (E[:, X[:, t + 1]].T * b[:, t + 1]) @ P.T; b[:, t] /= b[:, t].sum(1, keepdims=True)
    f = np.einsum('ntk,ka->nta', pre * b, E); f /= f.sum(-1, keepdims=True); w = np.einsum('ntk,ka->nta', pre, E); return s, -np.log(np.take_along_axis(f, X[..., None], 2)[..., 0]), f, w
def coef(s, v, y, eps):
    """maximum likelihood of P(kept) = 1 - eps + eps * exp(-(a s - b v)), y = kept counts out of n"""
    from scipy.optimize import minimize
    k, n = y; f = lambda p: -(k * np.log(np.clip(1 - eps + eps * np.exp(-np.clip(p[0] * s - p[1] * v, 0, 50)), 1e-12, 1 - 1e-12)) + (n - k) * np.log(np.clip(eps * (1 - np.exp(-np.clip(p[0] * s - p[1] * v, 1e-9, 50))), 1e-12, 1))).sum() / k.size
    return minimize(f, [.5, .2], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-9)).x.round(3).tolist()
if __name__ == '__main__':
    t0 = time.time(); N = 40000; X = torch.tensor(sample(N), device=D); V = torch.tensor(sample(2000), device=D); net = Net(A, T=T, d=128, L=3, h=4, p=0.).to(D); val = lambda: (net.eval(), nll(net, V)[0].mean().item(), net.train())[1]
    with torch.no_grad(): pass
    @torch.no_grad()
    def val(): net.eval(); e = nll(net, V)[0].mean().item(); net.train(); return e
    e = train(net, lambda: (X[torch.randint(N, (256,), device=D)], None), 3000, 2e-3, 500, val); Y = sample(200); s, r, f, w = exact(Y); print('val nll', round(e, 4), 'exact on test', s.mean().round(4), 'sec', round(time.time() - t0))
    q = [surprise(net, torch.tensor(y, device=D)) for y in Y]; S = np.array([a.cpu().numpy() for a, _ in q]); R = np.array([b.cpu().numpy() for _, b in q]); v, U = s - r, S - R; c = lambda a, b: round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4)
    o = dict(seed=seed, corr_s=c(s, S), corr_r=c(r, R), corr_v=c(v, U), mean_s=[s.mean(), S.mean()], mean_v=[v.mean(), U.mean()], min_exact_total=float(v.sum(1).min()))
    for eps in (.3,):
        for name, F_ in (('whole', f), ('past', w)):
            pk = np.take_along_axis(F_, Y[..., None], 2)[..., 0]; n = 20; k = g.binomial(n, 1 - eps + eps * pk); o[name] = dict(exact=coef(s, v, (k, n), eps), model=coef(S, U, (k, n), eps))
    print(json.dumps(o, default=float), 'sec', round(time.time() - t0))
