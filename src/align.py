"""Global alignment (Needleman-Wunsch) in compiled code; same result as exp.nw, which is the plain reference. align.py runs the comparison."""
import numpy as np, numba as nb
@nb.njit(cache=True)
def _nw(S, gap):
    n, m = S.shape; F = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1): F[i, 0] = gap * i
    for j in range(1, m + 1): F[0, j] = gap * j
    for i in range(1, n + 1):
        for j in range(1, m + 1): F[i, j] = max(F[i - 1, j - 1] + S[i - 1, j - 1], F[i - 1, j] + gap, F[i, j - 1] + gap)
    A = np.zeros((min(n, m), 2), np.int64); k = 0; i, j = n, m
    while i and j:
        if abs(F[i, j] - F[i - 1, j - 1] - S[i - 1, j - 1]) < 1e-9: i -= 1; j -= 1; A[k, 0] = i; A[k, 1] = j; k += 1
        elif abs(F[i, j] - F[i - 1, j] - gap) < 1e-9: i -= 1
        else: j -= 1
    return A[:k][::-1], F[n, m]
def nw(S, gap): a, s = _nw(np.ascontiguousarray(S, dtype=np.float64), gap); return a, s
if __name__ == '__main__':
    import time; from exp import nw as ref; g = np.random.default_rng(0); t = [0, 0]
    for k in range(400):
        n, m = g.integers(1, 90, 2); S = g.random((n, m)) * 2 - 1 if k % 2 else g.integers(-2, 3, (n, m)) * .5; a = time.time(); x = ref(S, -.6); b = time.time(); y = nw(S, -.6); t[0] += b - a; t[1] += time.time() - b; assert abs(x[1] - y[1]) < 1e-9 and x[0] == [tuple(z) for z in y[0].tolist()], k
    print('400 alignments agree; seconds', [round(z, 2) for z in t])
