"""Machine-made tunes on the rhythms of held-out human tunes. usage: gen.py make FOLD [n] | fit [B]
make: for n held-out tunes, one tune per sampler from a second network (net_FOLDb.pt, other seed, same held-out families): temperature 1, .8, .6 and nucleus .9; s and r of the human and of
      the machine tunes under the first network, which has seen neither
fit : difference machine - human in mean s, mean v and in v at equal s (v regressed on s, s^2, the rhythm controls and the sampler), and predicted change rate from ret.py; bootstrap over templates"""
import sys, os, glob, json, pickle, numpy as np; from exp import W, PK, A
S = dict(t1=(1., 1.), t08=(.8, 1.), t06=(.6, 1.), p09=(1., .9))
def make(fold, n=150):
    import torch; from model import Net, surprise; from choice import CP; KEY = {o['id'] for o in pickle.load(open(CP, 'rb'))}; D = 'cuda'; torch.manual_seed(fold); g = np.random.default_rng(fold); X = [o for o in pickle.load(open(PK, 'rb')) if o['fold'] == fold and 24 <= len(o['x']) <= 160 and o['id'] in KEY]; X = [X[i] for i in g.permutation(len(X))[:n]]
    def load(f): m = Net(A, (8, 5, 4, 7), T=250, d=192, L=4, h=6, p=.15).to(D); m.load_state_dict(torch.load(os.path.join(W, f), weights_only=True)); return m.eval()
    judge, gen = load(f'net_{fold}.pt'), load(f'net_{fold}b.pt'); out = []
    for o in X:
        T = len(o['x']); c = torch.tensor(o['c'], device=D); K = len(S); x = torch.zeros((K, T), dtype=torch.long, device=D); te = torch.tensor([v[0] for v in S.values()], device=D)[:, None]; tp = torch.tensor([v[1] for v in S.values()], device=D)[:, None]
        with torch.no_grad():
            for t in range(T):
                q = (gen(x[:, :t + 1], c[None, :t + 1].expand(K, -1, -1))[:, t] / te).softmax(-1); z, i = q.sort(-1, descending=True); z[(z.cumsum(-1) - z) > tp] = 0; x[:, t] = i.gather(1, torch.multinomial(z, 1))[:, 0]
        R = dict(id=o['id'], fam=o['fam'], kind=o['kind'], c=o['c'], d=o['d'], human=[o['x'], *surprise(judge, torch.tensor(o['x'], device=D, dtype=torch.long), c, 2048)]); R.update({k: [x[j].cpu().numpy(), *surprise(judge, x[j], c, 2048)] for j, k in enumerate(S)}); out.append({k: [z if isinstance(z, np.ndarray) else z.cpu().numpy() for z in v] if isinstance(v, list) else v for k, v in R.items()})
    pickle.dump(out, open(os.path.join(W, f'gen_{fold}.pkl'), 'wb')); m = lambda k, j: np.concatenate([o[k][j] for o in out]).mean(); print('fold', fold, len(out), 'templates |', ' | '.join(f"{k} s {m(k, 1):.3f} v {m(k, 1) - m(k, 2):.3f}" for k in ('human', *S)), flush=True)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; make(int(a[0]), int(a[1]) if len(a) > 1 else 150) if c == 'make' else None
