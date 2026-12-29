"""A small causal transformer over note sequences, and surprise by substitution.
s(t) = -log p(x_t | x_<t)          surprise when the note arrives
r(t) = -log p(x_t | x_/=t)         surprise that is left when the whole sequence is known
v(t) = s(t) - r(t)                 surprise that the later notes explain
r is exact for the model: p(x_t | x_/=t) = p(x) / sum_a p(x with x_t := a), so one causal model gives both terms and they are consistent."""
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(.42)   # two processes share one 6 GB card
class Block(nn.Module):
    def __init__(s, d, h, p):
        super().__init__(); s.h = h; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.q = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.m = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p)); s.p = p
    def forward(s, x):
        B, T, D = x.shape; q, k, v = s.q(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4); a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.p if s.training else 0.); x = x + s.o(a.transpose(1, 2).reshape(B, T, D)); return x + s.m(s.n2(x))
class Net(nn.Module):
    """vocab A of pitches; cond: list of sizes of known per-note features (duration, metre, phrase position), which are given for the note to be predicted."""
    def __init__(s, A, cond=(), T=256, d=192, L=4, h=6, p=.1):
        super().__init__(); s.A = A; s.e = nn.Embedding(A + 1, d); s.c = nn.ModuleList(nn.Embedding(n, d) for n in cond); s.pos = nn.Embedding(T, d); s.b = nn.ModuleList(Block(d, h, p) for _ in range(L)); s.n = nn.LayerNorm(d); s.f = nn.Linear(d, A); s.dr = nn.Dropout(p)
    def forward(s, x, c=None):   # x: B,T notes (pad = -1 at the end); returns log-probabilities B,T,A of note t given x_<t and all features up to t
        i = torch.cat([torch.full_like(x[:, :1], s.A), x[:, :-1].clamp(min=0)], 1); z = s.e(i) + s.pos.weight[:x.shape[1]]
        for k, m in enumerate(s.c): z = z + m(c[..., k])
        z = s.dr(z)
        for b in s.b: z = b(z)
        return F.log_softmax(s.f(s.n(z)).float(), -1)
def nll(net, x, c=None): l = net(x, c); m = x >= 0; return -(l.gather(-1, x.clamp(min=0)[..., None])[..., 0] * m), m
def train(net, get, steps, lr=1e-3, log=0, val=None):
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.05, betas=(.9, .95)); sc = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / 200) * (.5 + .5 * math.cos(math.pi * i / steps))); best = (9e9, None); net.train()
    for i in range(steps):
        x, c = get()
        with torch.autocast('cuda', torch.bfloat16): l, m = nll(net, x, c)
        l = l.sum() / m.sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step()
        if log and (i + 1) % log == 0:
            e = val() if val else l.item(); print(i + 1, round(l.item(), 4), round(e, 4), flush=True)
            if e < best[0]: best = (e, {k: v.detach().clone() for k, v in net.state_dict().items()})
    if best[1]: net.load_state_dict(best[1])
    net.eval(); return best[0]
@torch.no_grad()
def surprise(net, x, c=None, batch=4096, amp=True, tables=False):
    """x: 1-d tensor of T notes; returns s, r (nats), or with tables the full log-probabilities T,A given the past and given all other notes."""
    T, A = len(x), net.A; batch = min(batch, max(64, 160000 // T)); Y = x.repeat(T * A, 1); i = torch.arange(T, device=x.device).repeat_interleave(A); Y[torch.arange(T * A), i] = torch.arange(A, device=x.device).repeat(T); L = []
    for k in range(0, T * A, batch):
        y = Y[k:k + batch]
        with torch.autocast('cuda', torch.bfloat16, enabled=amp): l, _ = nll(net, y, None if c is None else c.expand(len(y), -1, -1))
        L.append(-l.double().sum(1))
    P = torch.cat(L).view(T, A)
    if tables: return net(x[None], None if c is None else c[None])[0].double(), P.log_softmax(1)
    s, _ = nll(net, x[None], None if c is None else c[None]); return s[0].double(), -P.log_softmax(1)[torch.arange(T), x]
