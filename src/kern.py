"""Read **kern melodies of the Meertens Tune Collections: one voice, phrases in braces."""
import re, glob, os, sys, json
from fractions import Fraction as Q
STEP = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11); DEG = dict(c=0, d=1, e=2, f=3, g=4, a=5, b=6)
def note(tok):
    """returns (midi or None, diatonic index, duration in quarters, tie, open phrase, close phrase)"""
    t = tok.split(' ')[0]; grace = 'q' in t.lower(); m = re.search(r'(\d+)(%\d+)?(\.*)', t)
    if grace or not m: return None
    n = int(m[1]); d = Q(4, n) if n else Q(8 * 2 ** (len(m[1]) - 1)); d *= Q(1) if not m[2] else Q(int(m[2][1:])); d = d * (2 - Q(1, 2 ** len(m[3]))); p = re.search(r'([a-gA-G])\1*', t)
    if 'r' in t or not p: return None, None, d, '', '{' in t, '}' in t
    s = p[0]; l = s[0].lower(); o = 4 + len(s) - 1 if s[0].islower() else 4 - len(s); alt = t.count('#') - t.count('-'); return 12 * (o + 1) + STEP[l] + alt, 7 * o + DEG[l], d, '[' if '[' in t else ']' if ']' in t else '_' if '_' in t else '', '{' in t, '}' in t
def read(path):
    """dict(id, tonic, mode, notes=[(midi, diatonic, onset, duration, bar position or -1, bar length, phrase)])"""
    lines = open(path, encoding='utf-8', errors='replace').read().split('\n'); on = Q(0); ph = -1; N = []; met = None; tonic = mode = None; bar = Q(0); L = []; anc = None; bars = []; spine = 0
    for l in lines:
        c = l.split('\t')
        if l.startswith('**'): spine = c.index('**kern')
        if not l or l.startswith('!'): continue
        t = c[min(spine, len(c) - 1)]
        if t.startswith('*'):
            k = re.match(r'^\*([a-gA-G])([#-]*):?(\w*)', t)
            if k and ':' in t: tonic = (STEP[k[1].lower()] + k[2].count('#') - k[2].count('-')) % 12, DEG[k[1].lower()]; mode = k[3] or ('maj' if k[1].isupper() else 'min')
            k = re.match(r'^\*M(\d+)/(\d+)', t)
            if k: met = Q(int(k[1]) * 4, int(k[2]))
            continue
        if t.startswith('='): bars.append(on); continue
        if t == '.': continue
        r = note(t)
        if r is None: continue
        m, dia, d, tie, op, cl = r
        if op: ph += 1
        if m is not None:
            if tie in (']', '_') and N and N[-1][0] == m: N[-1][3] += d
            else: N.append([m, dia, on, d, met, max(ph, 0)])
        on += d
    out = []; import bisect
    for m, dia, o, d, me, p in N:
        i = bisect.bisect_right(bars, o); b0 = bars[i - 1] if i else (bars[0] - me if bars and me else None); out.append((m, dia, o, d, (o - b0) if b0 is not None else None, me, p))
    return dict(id=os.path.basename(path)[:-4], tonic=tonic, mode=mode, notes=out)
if __name__ == '__main__':
    F = sorted(glob.glob(sys.argv[1], recursive=True)); print(len(F))
    for f in F:
        r = read(f); n = r['notes']; print(r['id'], r['tonic'], r['mode'], len(n), 'phrases', len({x[-1] for x in n}), 'range', min(x[0] for x in n), max(x[0] for x in n), 'metre', n[0][5], 'pos', [str(x[4]) for x in n[:6]])
