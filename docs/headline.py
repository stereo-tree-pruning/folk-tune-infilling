"""Weights of the two explanations for clusters of changed notes (Table 3). usage: python docs/headline.py"""
import os, re, json, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TH = dict(light=dict(bg='#ffffff', ink='#191919', sec='#666666', grid='#e7e7e7', blue='#3965bb', orange='#e0813c', aqua='#2fa08c'), dark=dict(bg='#0d1117', ink='#efefef', sec='#9c9c9c', grid='#303030', blue='#5b86dc', orange='#d9793a', aqua='#2fa08c'))
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'], 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True})
def num(s): return float(re.sub(r'\\$|\\^.*|\\\\%|,', '', s.replace('$-$', '-')).strip())
def table(name): return [[c.strip() for c in l.split('&')] for l in open(os.path.join(H, 'tables', name + '.tex'), encoding='utf8').read().replace('\\midrule', '').replace('\\\\', '\n').split('\n') if '&' in l]
def axes(a, t, axis='x'):
    a.tick_params(length=0, colors=t['sec']); a.grid(axis=axis, color=t['grid'], lw=.8); a.spines['bottom'].set_color(t['grid']); a.set_facecolor('none')
def legend(f, t, items, x, y):
    f.legend(handles=[plt.Line2D([], [], marker=m, color=t[c] if m == 'none' else 'none', lw=2, ls=ls, markerfacecolor=t[c], markeredgecolor='none', markersize=9, label=l) for l, c, m, ls in items], loc='upper left', bbox_to_anchor=(x, y), ncol=len(items), frameon=False, labelcolor=t['ink'], handletextpad=.4, columnspacing=1.8, borderaxespad=0, borderpad=0, handlelength=1.4)
def title(f, t, s, sub): f.text(.012, .985, s, ha='left', va='top', fontsize=14.5, fontweight='bold', color=t['ink']); f.text(.012, .9, sub, ha='left', va='top', fontsize=11, color=t['sec'])
def dot(a, t, x, y, c, s=95): a.scatter(x, y, s=s, color=t[c], edgecolor=t['bg'], lw=1.6, zorder=4, clip_on=False)
D = json.load(open(os.path.join(H, 'results', 'numbers_blocks.json')))['mixed']; P = [('tune families', 'Dutch tune families'), ('simulated: whole tune', 'Simulated: singers who\nuse the whole tune'), ('simulated: notes before', 'Simulated: singers who\nuse only the past')]; S = [('len1', '1 note'), ('len2', '2 notes'), ('len3', '3 notes'), ('len4_12', '4 to 12')]
def draw(t):
    f, ax = plt.subplots(1, 3, figsize=(9.6, 4.1), sharex=True, sharey=True); f.subplots_adjust(left=.085, right=.985, top=.6, bottom=.16, wspace=.1); title(f, t, 'Changed notes fit the notes that follow', 'Weight of each explanation for the new notes, by number of neighbouring notes changed together, with 95% intervals')
    for a, (k, n) in zip(ax, P):
        axes(a, t); a.set_title(n, loc='left', fontsize=11, color=t['ink'], pad=8)
        for i, (s, _) in enumerate(S):
            for v, c, y in (('w', 'blue', .13), ('b', 'orange', -.13)): r = D[k][s]; a.plot(r[v + '_ci'], [-i + y] * 2, color=t[c], lw=2.2, zorder=3, solid_capstyle='round'); dot(a, t, r[v], -i + y, c, 80)
        a.set_xlim(0, .7); a.set_xticks([0, .2, .4, .6]); a.set_xlabel('weight', color=t['sec'])
    ax[0].set_yticks([-i for i in range(4)], [n for _, n in S], color=t['ink']); ax[0].set_ylim(-3.5, .5)
    legend(f, t, [('fits the whole tune', 'blue', 'o', ''), ('fits only the notes before', 'orange', 'o', '')], .012, .82); return f
for mode, t in TH.items(): f = draw(t); f.savefig(os.path.join(H, 'docs', f'headline-{mode}.png'), dpi=190, transparent=True); plt.close(f)
