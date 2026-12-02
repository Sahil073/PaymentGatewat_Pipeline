"""Temporal graph neural network (plain PyTorch, no PyG needed).

For each transaction and each entity type (card, address, email domain, device) we look at the K most
recent EARLIER transactions sharing that entity. Each neighbour is encoded together with its time gap,
an attention layer weighs the neighbours, and the pooled messages are combined with the transaction's own
features. Neighbour LABELS are never used, so the model is valid under any label delay.
Attention weights are kept for explanations."""
import numpy as np
import torch, torch.nn as nn
from .config import *

class TemporalGraphNet(nn.Module):
    def __init__(self, n_feat, n_ent, d=64, dropout=0.2):
        super().__init__()
        self.E = n_ent
        self.self_enc = nn.Sequential(nn.Linear(n_feat, d), nn.ReLU())
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(n_feat + 1, d), nn.ReLU()) for _ in range(n_ent)])
        self.att = nn.ModuleList([nn.Linear(2 * d, 1) for _ in range(n_ent)])
        self.out = nn.Sequential(nn.Linear(d * (n_ent + 1) + n_ent, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x, nx, ndt, mask, return_att=False):
        # x: (B,F)  nx: (B,E,K,F)  ndt: (B,E,K)  mask: (B,E,K) bool
        h = self.self_enc(x); parts = [h]; flags = []; atts = []
        K = nx.shape[2]
        for e in range(self.E):
            m = self.msg[e](torch.cat([nx[:, e], ndt[:, e].unsqueeze(-1)], -1))              # (B,K,d)
            s = self.att[e](torch.cat([h.unsqueeze(1).expand_as(m), m], -1)).squeeze(-1)      # (B,K)
            s = s.masked_fill(~mask[:, e], -1e9)
            a = torch.softmax(s, -1) * mask[:, e].any(-1, keepdim=True).float()               # 0 if no neighbours
            parts.append((a.unsqueeze(-1) * m).sum(1))
            flags.append(mask[:, e].float().sum(-1, keepdim=True) / K)
            atts.append(a)
        logit = self.out(torch.cat(parts + flags, -1)).squeeze(-1)
        return (logit, torch.stack(atts, 1)) if return_att else logit

class GNNModel:
    """Same interface as XGBModel: fit(row_ids, seed) / predict(row_ids)."""
    def __init__(self, X, y, NB, DT, fit_mask, epochs=5, batch=2048, lr=2e-3, name="temporal_gnn"):
        mu = np.nanmean(X[fit_mask], 0); sd = np.nanstd(X[fit_mask], 0) + 1e-6
        Xs = np.nan_to_num((X - mu) / sd, nan=0.0).astype("float32")
        self.X = torch.from_numpy(Xs); self.y = torch.from_numpy(y.astype("float32"))
        self.NB = torch.from_numpy(NB); self.DT = torch.from_numpy(DT)
        self.epochs, self.batch, self.lr, self.name = epochs, batch, lr, name
        self.net = None

    def _batch(self, idx):
        nb = self.NB[idx]; mask = nb >= 0
        nx = self.X[nb.clamp(min=0)]
        return self.X[idx], nx, self.DT[idx], mask

    def fit(self, idx, seed=0):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        self.net = TemporalGraphNet(self.X.shape[1], self.NB.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        pos_w = torch.tensor(5.0); lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        idx = np.asarray(idx); self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(len(idx))
            for i in range(0, len(perm), self.batch):
                b = torch.from_numpy(idx[perm[i:i + self.batch]])
                x, nx, ndt, mask = self._batch(b)
                loss = lossf(self.net(x, nx, ndt, mask), self.y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def predict(self, idx, return_att=False):
        self.net.eval(); idx = np.asarray(idx); out, atts = [], []
        for i in range(0, len(idx), 8192):
            b = torch.from_numpy(idx[i:i + 8192]); x, nx, ndt, mask = self._batch(b)
            if return_att:
                lg, a = self.net(x, nx, ndt, mask, True); atts.append(a.numpy())
            else:
                lg = self.net(x, nx, ndt, mask)
            out.append(torch.sigmoid(lg).numpy())
        s = np.concatenate(out)
        return (s, np.concatenate(atts)) if return_att else s
