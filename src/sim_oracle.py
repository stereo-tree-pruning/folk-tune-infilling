"""Like exp.py train, but with the true s and r of the synthetic source. usage: sim_oracle.py SIMDIR OUTDIR"""
import sys, os, pickle, shutil, numpy as np, synth as Y
a, b = sys.argv[1:3]; os.makedirs(b, exist_ok=True); shutil.copy(os.path.join(a, 'tunes.pkl'), b); O = pickle.load(open(os.path.join(b, 'tunes.pkl'), 'rb')); L = {}; [L.setdefault(len(o['x']), []).append(o) for o in O if o['fam']]; out = {}
for n, G in L.items():
    Y.T = n; s, r, *_ = Y.exact(np.array([o['x'] - 14 for o in G])); out.update({o['id']: (s[i], r[i]) for i, o in enumerate(G)})
pickle.dump(out, open(os.path.join(b, 'sur_0.pkl'), 'wb')); print(len(out), 'variants, mean s, v', np.mean([x[0].mean() for x in out.values()]).round(4), np.mean([(x[0] - x[1]).mean() for x in out.values()]).round(4))
