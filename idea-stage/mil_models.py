#!/usr/bin/env python
"""Frozen-feature MIL aggregators for METHOD_BENCHMARK_PROTOCOL.md, rewritten inside the project from the original papers and
the structure of their official code (the official repositories could not be fetched on this account). Settings are the
protocol's locked ones; every model returns one score per bag (higher = positive) and its own training loss."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- ABMIL (Ilse et al. 2018), gated attention; same module as tile_gpu.py ----------

class ABMIL(nn.Module):
    def __init__(self, d, hidden=256, dropout=.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.v, self.u, self.w = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, label=None):
        h = self.fc(x)
        a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(1), 0)
        return self.out(a @ h).squeeze(), None

    def loss(self, s, extra, y, ratio):
        """ratio: negatives / positives in the training part, the positive class weight."""
        return F.binary_cross_entropy_with_logits(s, y.float(), pos_weight=ratio)


# ---------- CLAM-SB (Lu et al. 2021), small configuration ----------

def smooth_top1_svm(logits, target, alpha=1.0, tau=1.0):
    """Smooth top-1 SVM (Berrada et al. 2018), the instance loss of the CLAM README: tau * logsumexp((alpha * [j != y] + s_j) / tau) - s_y."""
    margin = alpha * (1 - F.one_hot(target, logits.shape[1]).float())
    return (tau * torch.logsumexp((margin + logits) / tau, 1) - logits.gather(1, target[:, None]).squeeze(1)).mean()


class CLAMSB(nn.Module):
    def __init__(self, d, dropout=.25, k_sample=8, bag_weight=.7):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(dropout))
        self.a = nn.Sequential(nn.Linear(512, 256), nn.Tanh(), nn.Dropout(dropout))
        self.b = nn.Sequential(nn.Linear(512, 256), nn.Sigmoid(), nn.Dropout(dropout))
        self.c = nn.Linear(256, 1)
        self.classifier = nn.Linear(512, 2)
        self.instance = nn.ModuleList([nn.Linear(512, 2) for _ in range(2)])
        self.k, self.bag_weight = k_sample, bag_weight

    def forward(self, x, label=None):
        h = self.fc(x)
        A = torch.softmax(self.c(self.a(h) * self.b(h)).squeeze(1), 0)
        logits = self.classifier(A @ h)
        inst = None
        if label is not None:
            # Not subtyping: only the classifier of the bag's own class is trained, top-k attended as positive, bottom-k as negative.
            k = min(self.k, len(h))
            top, bot = torch.topk(A, k).indices, torch.topk(-A, k).indices
            inst_x = torch.cat([h[top], h[bot]])
            inst_y = torch.cat([torch.ones(k, dtype=torch.long), torch.zeros(k, dtype=torch.long)]).to(x.device)
            inst = smooth_top1_svm(self.instance[int(label)](inst_x), inst_y)
        return logits[1] - logits[0], (logits, inst)

    def loss(self, s, extra, y, ratio):
        logits, inst = extra
        bag = F.cross_entropy(logits[None], y.long().reshape(1), weight=torch.stack([torch.ones_like(ratio), ratio]))
        return bag if inst is None else self.bag_weight * bag + (1 - self.bag_weight) * inst


# ---------- TransMIL (Shao et al. 2021) with Nystrom attention (Xiong et al. 2021) ----------

def pinv_iter(x, iters=6):
    abs_x = x.abs()
    z = x.transpose(-1, -2) / (abs_x.sum(-1).max() * abs_x.sum(-2).max())
    I = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (13 * I - xz @ (15 * I - xz @ (7 * I - xz)))
    return z


class NystromAttention(nn.Module):
    def __init__(self, dim=512, heads=8, dim_head=64, landmarks=256, pinv_iterations=6, residual=True, kernel=33, dropout=.1):
        super().__init__()
        self.heads, self.m, self.iters, self.scale = heads, landmarks, pinv_iterations, dim_head ** -.5
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(dropout))
        self.res = nn.Conv2d(heads, heads, (kernel, 1), padding=(kernel // 2, 0), groups=heads, bias=False) if residual else None

    def forward(self, x):
        b, n, _ = x.shape
        m = self.m
        if n % m:
            x = F.pad(x, (0, 0, m - n % m, 0))
        q, k, v = self.to_qkv(x).chunk(3, -1)
        q, k, v = (t.reshape(b, -1, self.heads, t.shape[-1] // self.heads).transpose(1, 2) for t in (q, k, v))
        q = q * self.scale
        l = math.ceil(n / m)
        ql = q.reshape(b, self.heads, m, l, -1).sum(3) / l
        kl = k.reshape(b, self.heads, m, l, -1).sum(3) / l
        a1 = torch.softmax(q @ kl.transpose(-1, -2), -1)
        a2 = torch.softmax(ql @ kl.transpose(-1, -2), -1)
        a3 = torch.softmax(ql @ k.transpose(-1, -2), -1)
        out = (a1 @ pinv_iter(a2, self.iters)) @ (a3 @ v)
        if self.res is not None:
            out = out + self.res(v)
        out = out.transpose(1, 2).reshape(b, -1, out.shape[1] * out.shape[-1])
        return self.to_out(out)[:, -n:]


class TransLayer(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim=dim, heads=8, dim_head=dim // 8, landmarks=dim // 2)

    def forward(self, x):
        return x + self.attn(self.norm(x))


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.p7, self.p5, self.p3 = (nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim) for k in (7, 5, 3))

    def forward(self, x, H, W):
        cls, feat = x[:, :1], x[:, 1:]
        f = feat.transpose(1, 2).reshape(x.shape[0], -1, H, W)
        f = self.p7(f) + f + self.p5(f) + self.p3(f)
        return torch.cat([cls, f.flatten(2).transpose(1, 2)], 1)


class TransMIL(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(d, 512), nn.ReLU())
        self.cls = nn.Parameter(torch.randn(1, 1, 512))
        self.layer1, self.layer2, self.ppeg = TransLayer(), TransLayer(), PPEG()
        self.norm = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 2)

    def forward(self, x, label=None):
        h = self.fc1(x)[None]
        n = h.shape[1]
        H = W = math.ceil(math.sqrt(n))
        h = torch.cat([h, h[:, :H * W - n]], 1)
        h = torch.cat([self.cls, h], 1)
        h = self.layer2(self.ppeg(self.layer1(h), H, W))
        logits = self.fc2(self.norm(h)[:, 0])[0]
        return logits[1] - logits[0], logits

    def loss(self, s, logits, y, ratio):
        return F.cross_entropy(logits[None], y.long().reshape(1), weight=torch.stack([torch.ones_like(ratio), ratio]))


class Lookahead(torch.optim.Optimizer):
    """Lookahead (Zhang et al. 2019) around an inner optimizer, k=6, alpha=0.5."""

    def __init__(self, inner, k=6, alpha=.5):
        self.inner, self.k, self.alpha, self.steps = inner, k, alpha, 0
        self.param_groups = inner.param_groups
        self.defaults = inner.defaults
        self.state = inner.state
        self.slow = [[p.detach().clone() for p in g["params"]] for g in self.param_groups]

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = self.inner.step(closure)
        self.steps += 1
        if self.steps % self.k == 0:
            for g, slow in zip(self.param_groups, self.slow):
                for p, s in zip(g["params"], slow):
                    s.add_(p.detach() - s, alpha=self.alpha)
                    p.data.copy_(s)
        return loss


# ---------- STAMP / marugoto transformer, NBE settings ----------

class Block(nn.Module):
    def __init__(self, dim=512, heads=8, dim_head=64, mlp=512, dropout=0.):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.heads, self.dh = heads, dim_head
        self.qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = (t.reshape(b, n, self.heads, self.dh).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, -1))
        return x + self.ff(self.n2(x))


class STAMPViT(nn.Module):
    def __init__(self, d, dim=512, depth=2):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, dim), nn.ReLU())
        self.cls = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.ModuleList([Block(dim) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2))

    def forward(self, x, label=None):
        """x: (bags, tiles, d) or (tiles, d)."""
        single = x.dim() == 2
        h = self.fc(x[None] if single else x)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], 1)
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(h[:, 0])
        s = logits[:, 1] - logits[:, 0]
        return (s[0] if single else s), logits

    def loss(self, s, logits, y, ratio):
        return F.cross_entropy(logits, y.long().reshape(-1), weight=torch.stack([torch.ones_like(ratio), ratio]))


def selftest(device="cpu"):
    torch.manual_seed(0)
    x = torch.randn(1000, 64, device=device)
    for M in (ABMIL, CLAMSB, TransMIL, STAMPViT):
        m = M(64).to(device)
        s, extra = m(x, label=1)
        assert s.dim() == 0 and torch.isfinite(s), M.__name__
    a = torch.softmax(3 * torch.eye(8) + .1 * torch.randn(2, 8, 8), -1)
    assert torch.allclose(pinv_iter(a, 20) @ a, torch.eye(8).expand(2, 8, 8), atol=1e-3)
    for M in (ABMIL, CLAMSB, TransMIL):
        m = M(64)
        s, extra = m(x, label=1)
        m.loss(s, extra, torch.tensor(1.), torch.tensor(3.)).backward()
    s, logits = STAMPViT(64)(torch.randn(4, 512, 64))
    assert s.shape == (4,)
    print("mil_models self test passed", flush=True)


if __name__ == "__main__":
    selftest()
