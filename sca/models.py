"""Profiled SCA distinguishers: MLP, 1-D CNN (ASCAD/Cagli-style), GRU. All are multi-head:
one shared trunk and N_TARGETS classification heads (one per (round, byte) intermediate)."""
import torch
import torch.nn as nn


class Heads(nn.Module):
    def __init__(self, d, n_heads, n_classes):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(d, n_classes) for _ in range(n_heads)])

    def forward(self, z):
        return torch.stack([h(z) for h in self.heads], 1)          # (B, heads, classes)


class MLP(nn.Module):
    def __init__(self, L, n_heads, n_classes, width=256, depth=4, p=0.2):
        super().__init__()
        layers, d = [], L
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(p)]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.out = Heads(width, n_heads, n_classes)

    def forward(self, x):                                           # x: (B, L)
        return self.out(self.trunk(x))


class CNN(nn.Module):
    """Conv(k=11)-BN-ReLU-AvgPool blocks as in the ASCAD CNN, scaled down for short traces."""
    def __init__(self, L, n_heads, n_classes, chans=(32, 64, 128), k=11, p=0.2):
        super().__init__()
        layers, c_in = [], 1
        for c in chans:
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.AvgPool1d(2)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        d = c_in * (L // 2 ** len(chans))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(d, 256), nn.ReLU(), nn.Dropout(p))
        self.out = Heads(256, n_heads, n_classes)

    def forward(self, x):
        return self.out(self.fc(self.conv(x[:, None, :])))


class GRUNet(nn.Module):
    """Bidirectional GRU over the trace, average-pooled by 2 to shorten the sequence."""
    def __init__(self, L, n_heads, n_classes, hidden=64, pool=2, p=0.2):
        super().__init__()
        self.pool = nn.AvgPool1d(pool)
        self.gru = nn.GRU(1, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=p)
        self.fc = nn.Sequential(nn.Linear(4 * hidden, 256), nn.ReLU(), nn.Dropout(p))
        self.out = Heads(256, n_heads, n_classes)

    def forward(self, x):
        h, _ = self.gru(self.pool(x[:, None, :]).transpose(1, 2))   # (B, T, 2H)
        z = torch.cat([h.mean(1), h.max(1).values], 1)
        return self.out(self.fc(z))


class ZaidCNN(nn.Module):
    """Low-parameter CNN following Zaid et al. (TCHES 2020): small first-layer kernel (k=1) acting as a
    learned per-sample weighting, SELU activations, few filters, small dense layers.
    `desync=True` adds the second block whose kernel/pool width matches the expected misalignment."""
    def __init__(self, L, n_heads, n_classes, desync=False, dense=64):
        super().__init__()
        blocks = [(16, 1, 2), (32, 25, 25), (64, 3, 2)] if desync else [(8, 1, 2)]
        layers, c_in, T = [], 1, L
        for c, k, pool in blocks:
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.SELU(), nn.BatchNorm1d(c), nn.AvgPool1d(pool)]
            c_in, T = c, T // pool
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c_in * T, dense), nn.SELU(),
                                nn.Linear(dense, dense), nn.SELU())
        self.out = Heads(dense, n_heads, n_classes)
        for m in self.modules():                                    # He-uniform init as in the paper
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.out(self.fc(self.conv(x[:, None, :])))


class AttnHeads(nn.Module):
    """Per-head attention pooling over time, then a linear classifier. Each head learns *what* to look for,
    not *where*, so the network has no weights tied to absolute sample positions."""
    def __init__(self, c, n_heads, n_classes):
        super().__init__()
        self.score = nn.Conv1d(c, n_heads, 1)
        self.heads = nn.ModuleList([nn.Linear(2 * c, n_classes) for _ in range(n_heads)])

    def forward(self, f):                                            # f: (B, C, T)
        a = torch.softmax(self.score(f), -1)                         # (B, H, T)
        z = torch.einsum("bht,bct->bhc", a, f)                       # attention-weighted mean
        m = f.max(-1).values                                         # global max (shared context)
        return torch.stack([h(torch.cat([z[:, i], m], 1)) for i, h in enumerate(self.heads)], 1)


class GPCNN(nn.Module):
    """Position-independent CNN: dilated conv stack (receptive field ~ one cipher round) + attention pooling."""
    def __init__(self, L, n_heads, n_classes, chans=(32, 64, 64, 128), k=7):
        super().__init__()
        layers, c_in = [], 1
        for i, c in enumerate(chans):
            d = 2 ** i
            layers += [nn.Conv1d(c_in, c, k, padding=d * (k // 2), dilation=d), nn.BatchNorm1d(c), nn.ReLU()]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.out = AttnHeads(c_in, n_heads, n_classes)

    def forward(self, x):
        return self.out(self.conv(x[:, None, :]))


def build(arch, L, n_heads, n_classes):
    return {"mlp": MLP, "cnn": CNN, "gru": GRUNet, "zaid": ZaidCNN,
            "zaidds": lambda *a: ZaidCNN(*a, desync=True), "gpcnn": GPCNN}[arch](L, n_heads, n_classes)
