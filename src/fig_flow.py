"""Flow of the method on the tune family of Figure 1: alignment, the two conditional distributions, and the weights of the choice model with the results of analyse.py."""
from fig1 import *; from flow import Flow
g, i, k, t = L[0]; o = C[i]; q = np.exp(Q[i][k]); x, y = o['x'], o['y']; A, B = 5, 5; J_ = range(t - A, t + B + 1); NM = {0: '1', 2: '2', 4: '3', 5: '4', 7: '5', 9: '6', 11: '7'}; nm = lambda p: '–' if p < 0 else NM[(int(p) - 14) % 12]; bg = TINT['grey']; BL, OR, AQ, VI = (C_[c] for c in ('blue', 'orange', 'aqua', 'violet'))
from exp import PK
cen = next(z for z in pickle.load(open(PK, 'rb')) if z['id'] == o['frame']); assert len(cen['x']) == len(x); rows = [o] + [next(p for p in C if p['id'] == n and p['frame'] == o['frame']) for n in ('NLB074469_01', 'NLB140491_01')] + [dict(id=cen['id'], y=np.asarray(cen['x']))]; print(o['fam'], [r['id'] for r in rows]); assert all(r['y'][t] == x[t] for r in rows[1:])
V = 2.08; d = Flow(FULL, V); f = d.f; s = .146
# alignment
X0 = .03; d.head(0, 1.68, 'a', 'Align a tune family', ic='genealogy'); d.text(X0, 1.77, 'scale degrees; one row per tune, 4 of 8', 5.9, SEC, 'left')
def strip(X, Y, v, w=s, col={}, fs=6.3, show=None):
    for n, j in enumerate(J_): c = col.get(j); vis = show is None or j in show; d.box(X + w * n, Y, w, .15, fc=(c or bg) if vis else 'white', ec='white' if vis else '#a9b0bb', lw=.8 if vis else .5, ls='-' if vis else (0, (2, 1.5))); vis and v(j) and d.text(X + w * (n + .5), Y + .072, v(j), fs, 'white' if c in (OR, BL) else INK, weight='bold' if c in (OR, BL) else 'normal')
for r, p in enumerate(rows): strip(X0, 1.51 - .168 * r, lambda j: nm(p['y'][j]), col={t: OR} if r == 0 else {})
d.text(X0, .82, 'original: what the others agree on', 5.9, SEC, 'left'); strip(X0, .57, lambda j: nm(x[j]), col={t: BL}); d.area(0, .06, 1.68, .36, PALE); d.text(X0 + .03, .24, f'isolated change: {nm(x[t])} became {nm(y[t])},\nits neighbours stayed', 6.1, ha='left')
# two singers
P0, w2 = 2.36, .118; ya, yb = 1.29, .36; YM = .97; d.head(2.12, 2.76, 'b', 'Refill the note in two ways')
d.line((X0 + 11 * s + .05, .645), (1.92, .645), (1.92, ya + .075), (2.3, ya + .075)); d.line((1.92, .645), (1.92, yb + .075), (2.3, yb + .075), tee=True)
for Y, ic, nm_, sh, c, dk, h in ((ya, 'microphone', 'forward singer: knows the notes before', range(t), AQ, 'aqua', 0), (yb, 'headphones', 'whole-tune singer: knows all other notes', J_, VI, 'violet', -1)):
    d.icon(ic, P0 + .08, Y + .31, .19); d.text(P0 + .22, Y + .31, nm_, 6.2, DARK[dk], ha='left'); strip(P0, Y, lambda j: nm(x[j]) if j != t else '?', w2, {}, 6, [j for j in sh] + [t]); X1 = P0 + 11 * w2; d.line((X1 + .04, Y + .075), (X1 + .22, Y + .075), c=c, lw=1.1)
    a = f.add_axes([(X1 + .28) / FULL, (Y - .06) / V, .74 / FULL, .27 / V]); cand = [19, 21, 23, 25, 26]; a.bar(range(5), q[h, cand], .66, color=c, ec=EDGE, lw=.4); a.set_ylim(0, 1); a.set_xlim(-.6, 4.6); a.set_yticks([]); a.set_xticks(range(5), [nm(p) for p in cand]); a.tick_params(length=0, pad=1.5, labelsize=5.9); [a.spines[z].set_visible(False) for z in ('left', 'top', 'right')]
    [a.text(z, q[h, p] + .06, f'{q[h, p]:.2f}'.lstrip('0'), ha='center', fontsize=5.4) for z, p in enumerate(cand) if q[h, p] > .015]
d.icon('artificial-intelligence', P0 + .08, YM, .19); d.text(P0 + .22, YM, 'one causal network gives both; below, it scores the\nwhole tune with each pitch in the gap and normalises', 5.7, SEC, 'left')
d.line((4.72, ya + .075), (4.86, ya + .075), (4.86, .9), (5.0, .9)); d.line((4.86, .9), (4.86, yb + .075), (4.72, yb + .075), head=False, tee=True)
# weights
ch = json.load(open(os.path.join(R, 'choice.json')))['isolated']; sm = {m: json.load(open(os.path.join(R, f'semi_{m}', 'choice.json')))['isolated'] for m in ('whole', 'past')}; d.head(5.04, 1.96, 'c', 'Weigh them, all isolated changes'); d.text(5.08, 1.75, r'$P(y)\propto p(y\mid x_{\neq t})^w\,p(y\mid x_{<t})^b\cdots$', 6.6, ha='left')
a = f.add_axes([5.42 / FULL, .3 / V, 1.5 / FULL, 1.24 / V]); a.set_xlim(-.04, 1.08); a.set_ylim(-.06, 1.08); a.set_xticks([0, .5, 1], ['0', '.5', '1']); a.set_yticks([0, .5, 1], ['0', '.5', '1']); a.set_xlabel('weight $w$ of the whole tune', fontsize=6.3, labelpad=1); a.set_ylabel('weight $b$ of the past', fontsize=6.3, labelpad=1)
for (u, v), c, dk, m, lab, (dx, dy), ha in (((0, 1), AQ, 'aqua', 'o', 'forward singer', (.07, .0), 'left'), ((1, 0), VI, 'violet', 'o', 'whole-tune\nsinger', (.05, .2), 'right'), ((sm['past']['whole'], sm['past']['past']), AQ, 'aqua', 'D', 'simulated', (.07, 0), 'left'), ((sm['whole']['whole'], sm['whole']['past']), VI, 'violet', 'D', 'simulated', (.0, -.13), 'center'), ((ch['whole'], ch['past']), OR, 'orange', '*', '1,069 real changes', (.02, .16), 'center')):
    a.plot(u, v, m, ms=dict(o=6, D=4.4)[m] if m != '*' else 9.5, mfc='white' if m == 'o' else c, mec=c if m == 'o' else EDGE, mew=1.4 if m == 'o' else .45, zorder=5, clip_on=False); a.text(u + dx, v + dy, lab, fontsize=6.1, color=DARK[dk], ha=ha, va='center', linespacing=1.1)
print({m: (round(z['whole'], 3), round(z['past'], 3)) for m, z in sm.items()}, round(ch['whole'], 3), round(ch['past'], 3), ch['notes']); assert ch['notes'] == 1069
p = d.check(); print(*p, sep='\n'); save(f, 'fig3_flow'); assert not p
