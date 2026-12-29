"""Compare the kern parser with the MIDI files of the collection, note by note. usage: check_midi.py ARCHIVE KRN_DIR [n]"""
import sys, tarfile, random, struct, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import kern
def midi(b):
    """onset and pitch of all notes, with onsets in quarters"""
    div = struct.unpack('>H', b[12:14])[0]; p = 14; N = []
    while p + 8 <= len(b):
        k, n = b[p:p + 4], struct.unpack('>I', b[p + 4:p + 8])[0]; p += 8; e = p + n
        if k != b'MTrk': p = e; continue
        t = 0; st = 0; on = {}
        def var(p):
            v = 0
            while True:
                c = b[p]; p += 1; v = v * 128 + (c & 127)
                if c < 128: return v, p
        while p < e:
            d, p = var(p); t += d; c = b[p]
            if c == 255: l, q = var(p + 2); p = q + l; continue
            if c in (240, 247): l, q = var(p + 1); p = q + l; continue
            if c & 128: st = c; p += 1
            h = st & 240
            if h in (128, 144):
                a, v = b[p], b[p + 1]; p += 2
                if h == 144 and v: on.setdefault(a, []).append(t)          # a repeated note may start before the first one ends
                elif on.get(a): N.append((on[a].pop(0) / div, a, t / div))
            else: p += 1 if h in (192, 208) else 2
        p = e
    return sorted(N)
if __name__ == '__main__':
    arc, kd = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 400; F = sorted(f[:-4] for f in os.listdir(kd) if f.endswith('.krn')); random.seed(1); W = set(random.sample(F, n)); same = notes = dur = tot = 0; bad = []; seen = 0
    with tarfile.open(arc, 'r|gz') as t:
        for m in t:
            b = os.path.basename(m.name)
            if m.isfile() and b[-4:] == '.mid' and b[:-4] in W:
                N = midi(t.extractfile(m).read()); K = kern.read(os.path.join(kd, b[:-4] + '.krn'))['notes']; seen += 1; a, c = [x[1] for x in N], [k[0] for k in K]; same += a == c; notes += len(c); tot += 1
                if a != c: bad.append((b[:-4], len(a), len(c)))
                else: dur += all(abs(float(k[2]) - x[0] + N[0][0] - float(K[0][2])) < .02 for x, k in zip(N, K))
                if seen == n: break
    print(seen, 'tunes', notes, 'notes; identical pitch sequence:', same, '; of these identical onsets:', dur, '; different:', bad[:12])
