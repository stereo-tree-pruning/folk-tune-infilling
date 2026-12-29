"""Figure 1: one real changed note. (a) the agreed tune and the variant, (b) what each kind of singer would put there, (c) surprise before and after hearing the rest. usage: fig1.py [index]"""
from style import *; import pickle, sys, csv; from choice import HOR
C = pickle.load(open(os.path.join(R, 'chg.pkl'), 'rb')); Q = {}; [Q.update(pickle.load(open(f, 'rb'))) for f in glob.glob(os.path.join(R, 'cht_[0-9].pkl'))]; REF = {}; [REF.update(pickle.load(open(f, 'rb'))) for f in glob.glob(os.path.join(R, 'ref_[0-9].pkl'))]; L = []
for i, o in enumerate(C):
    if i not in Q or not 24 <= len(o['x']) <= 48 or o['same'] < .9: continue
    for k, t in enumerate(o['t']):
        q = Q[i][k]; y, c = o['y'][t], o['x'][t]
        if o['alone'][k] and 7 < t < len(o['x']) - 8 and abs(y - c) > 1: L.append((q[-1, y] - q[0, y], i, k, t))   # example for which later notes matter most
L.sort(reverse=True)
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0; g, i, k, t = L[n]; o = C[i]; q = np.exp(Q[i][k]); x, y, c = o['x'], o['y'], o['x'][t]; print(len(L), 'candidates;', o['fam'], o['id'], 'frame', o['frame'], 'note', t, 'old', c, 'new', y[t], 'p past', q[0, y[t]].round(3), 'whole', q[-1, y[t]].round(3), 'n', o['n'])
    M = os.path.join(H, '..', 'data', 'mtc_full', 'MTC-FS-INST-2.0', 'metadata', 'MTC-FS-INST-2.0.csv'); print([(r[14], r[15], r[6], r[7]) for r in csv.reader(open(M, encoding='utf-8', errors='replace')) if r[0] in (o['id'], o['frame'])])
    a0, a1 = max(0, t - 9), min(len(x), t + 11); on = np.r_[0, np.cumsum(o['d'])]; f = plt.figure(figsize=(FULL, 1.78)); ax = [f.add_axes(z) for z in ([.05, .2, .385, .69], [.5, .2, .17, .69], [.735, .2, .26, .69])]; b = ax[0]; BL, OR, AQ, VI = (C_[z] for z in ('blue', 'orange', 'aqua', 'violet')); bar = lambda q, c, l: b.add_patch(plt.Rectangle((on[q], l - .42), on[q + 1] - on[q] - .1, .84, fc=c, ec=EDGE, lw=.45, zorder=3))
    lo, hi = min(x[a0:a1].min(), y[t]) - 2, max(x[a0:a1].max(), y[t]) + 2; NM = {0: '1', 2: '2', 3: r'$\flat$3', 4: '3', 5: '4', 7: '5', 8: r'$\flat$6', 9: '6', 10: r'$\flat$7', 11: '7'}; ti = [p for p in range(lo, hi + 1) if (p - 14) % 12 in (0, 2, 4, 5, 7, 9, 11)]; b.set_ylim(lo - .5, hi + .5); b.set_xlim(on[a0], on[a1]); b.axvspan(on[a0], on[t], color=PALE, zorder=0, lw=0)
    for p in ti: b.axhline(p, color=GRID, lw=.5, zorder=.5)
    for j in range(a0, a1): bar(j, C_['grey'] if j != t else BL, x[j])
    bar(t, OR, y[t])
    for z in ax[:2]: z.set_yticks(ti, [NM[(p - 14) % 12] for p in ti])
    b.set_xlabel('time (quarter notes)'); b.set_ylabel('scale degree'); b.text(on[t], lo + .1, 'notes before ', ha='right', va='bottom', color=SEC, fontsize=6.4); b.text(on[t + 1], lo + .1, ' notes after', ha='left', va='bottom', color=SEC, fontsize=6.4); lk = dict(arrowstyle='-', color=EDGE, lw=.5, shrinkB=0); b.annotate('agreed note', (on[t] + .2, c - .42), (on[t] + .7, c - 5.6 if c < y[t] else c + 1.2), fontsize=6.4, color=DARK['blue'], arrowprops=lk); b.annotate('note in the variant', (on[t] + .4, y[t] + .2), (on[t] + 1.5, y[t] + 1.1 if c < y[t] else y[t] - 1.6), fontsize=6.4, color=DARK['orange'], arrowprops=lk); panel(b, 'a', 'One note of a tune family', -.33)
    b = ax[1]; p = np.arange(lo, hi + 1); b.barh(p + .21, q[0, lo:hi + 1], .4, color=AQ, ec=EDGE, lw=.4, label='notes before'); b.barh(p - .21, q[-1, lo:hi + 1], .4, color=VI, ec=EDGE, lw=.4, label='whole tune'); b.set_ylim(lo - .5, hi + .5); b.set_xlim(0, 1); b.set_xticks([0, .5, 1], ['0', '.5', '1']); b.set_xlabel('probability of the pitch'); b.legend(loc='lower right', handlelength=1, borderaxespad=0); panel(b, 'b', 'Two ways to refill it', -.24)
    b = ax[2]
    if i in REF: s, r = REF[i][:, a0:a1]; j = np.arange(a0, a1); b.vlines(j, r, s, color='#c3c9d2', lw=2.4, zorder=1); b.axvline(t, color=BL, lw=.7, ls=(0, (2, 1.5)), zorder=0); b.plot(j, s, 'o', ms=4, color=AQ, label='$s_t$', **DOT); b.plot(j, r, 'o', ms=4, color=VI, label='$r_t$', **DOT); b.set_ylim(0, max(s.max(), r.max()) * 1.25); b.text(t - .3, max(s.max(), r.max()) * 1.23, 'the changed\nnote', fontsize=6.2, ha='right', va='top', color=DARK['blue'], linespacing=1.05)
    b.set_xlabel('note $t$'); b.set_ylabel('surprise (nats)'); b.legend(loc='upper right', ncol=2, handlelength=.8, columnspacing=1, borderaxespad=0); panel(b, 'c', 'What later notes explain', -.3); save(f, 'fig1_idea')
