# -*- coding: utf-8 -*-
"""Полносвязная сеть LR0: 64 → n_layers × hidden (ReLU, dropout) → 10.

Два бэкенда с одинаковым интерфейсом:
  * TorchMLP  — основной путь работы (PyTorch, Adam, CrossEntropy);
  * NumpyMLP  — запасной путь без PyTorch: те же слои, Adam и dropout вручную,
                нужен для проверки каркаса и для машин без torch.
"""
import numpy as np


# --------------------------------------------------------------------------
# PyTorch
# --------------------------------------------------------------------------
class TorchMLP:
    name = "torch"

    def __init__(self, n_features, n_classes, cfg, seed):
        import torch
        import torch.nn as nn

        self.torch = torch
        torch.manual_seed(seed)
        hidden = int(cfg["hidden"])
        layers = [nn.Linear(n_features, hidden), nn.ReLU()]
        if cfg["dropout"] > 0:
            layers.append(nn.Dropout(float(cfg["dropout"])))
        for _ in range(int(cfg["n_layers"]) - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
            if cfg["dropout"] > 0:
                layers.append(nn.Dropout(float(cfg["dropout"])))
        layers.append(nn.Linear(hidden, n_classes))
        self.net = nn.Sequential(*layers)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(cfg["lr"]),
                                    weight_decay=float(cfg["weight_decay"]))
        self.loss_fn = nn.CrossEntropyLoss()
        self.gen = torch.Generator().manual_seed(seed)

    def step(self, xb, yb):
        self.net.train()
        x = self.torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32))
        y = self.torch.from_numpy(np.ascontiguousarray(yb, dtype=np.int64))
        self.opt.zero_grad()
        loss = self.loss_fn(self.net(x), y)
        loss.backward()
        self.opt.step()
        return float(loss.item())

    def predict(self, X):
        self.net.eval()
        with self.torch.no_grad():
            x = self.torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
            return self.net(x).argmax(dim=1).numpy()

    def predict_proba(self, X):
        self.net.eval()
        with self.torch.no_grad():
            x = self.torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
            return self.torch.softmax(self.net(x), dim=1).numpy()

    def epoch_order(self, n):
        return self.torch.randperm(n, generator=self.gen).numpy()


# --------------------------------------------------------------------------
# NumPy
# --------------------------------------------------------------------------
class NumpyMLP:
    name = "numpy"

    def __init__(self, n_features, n_classes, cfg, seed):
        self.rng = np.random.default_rng(seed)
        hidden, layers = int(cfg["hidden"]), int(cfg["n_layers"])
        self.dropout = float(cfg["dropout"])
        self.lr = float(cfg["lr"])
        self.wd = float(cfg["weight_decay"])
        sizes = [n_features] + [hidden] * layers + [n_classes]
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i])
            self.W.append(self.rng.normal(0.0, scale, (sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def _forward(self, X, train):
        acts, masks = [X], []
        h = X
        for i in range(len(self.W) - 1):
            h = h @ self.W[i] + self.b[i]
            h = np.maximum(h, 0.0)
            if train and self.dropout > 0:
                m = (self.rng.random(h.shape) >= self.dropout) / (1.0 - self.dropout)
                h = h * m
                masks.append(m)
            else:
                masks.append(None)
            acts.append(h)
        logits = h @ self.W[-1] + self.b[-1]
        acts.append(logits)
        return acts, masks

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def step(self, xb, yb):
        n = len(xb)
        acts, masks = self._forward(xb, train=True)
        probs = self._softmax(acts[-1])
        loss = float(-np.log(np.maximum(probs[np.arange(n), yb], 1e-12)).mean())
        grad = probs.copy()
        grad[np.arange(n), yb] -= 1.0
        grad /= n
        grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            grads_W[i] = acts[i].T @ grad + self.wd * self.W[i]
            grads_b[i] = grad.sum(axis=0)
            if i > 0:
                grad = grad @ self.W[i].T
                if masks[i - 1] is not None:
                    grad = grad * masks[i - 1]
                grad = grad * (acts[i] > 0)
        self._adam(grads_W, grads_b)
        return loss

    def _adam(self, gW, gb, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i in range(len(self.W)):
            self.mW[i] = beta1 * self.mW[i] + (1 - beta1) * gW[i]
            self.vW[i] = beta2 * self.vW[i] + (1 - beta2) * (gW[i] ** 2)
            mhat = self.mW[i] / (1 - beta1 ** self.t)
            vhat = self.vW[i] / (1 - beta2 ** self.t)
            self.W[i] -= self.lr * mhat / (np.sqrt(vhat) + eps)
            self.mb[i] = beta1 * self.mb[i] + (1 - beta1) * gb[i]
            self.vb[i] = beta2 * self.vb[i] + (1 - beta2) * (gb[i] ** 2)
            mhat = self.mb[i] / (1 - beta1 ** self.t)
            vhat = self.vb[i] / (1 - beta2 ** self.t)
            self.b[i] -= self.lr * mhat / (np.sqrt(vhat) + eps)

    def predict(self, X):
        acts, _ = self._forward(X, train=False)
        return acts[-1].argmax(axis=1)

    def predict_proba(self, X):
        acts, _ = self._forward(X, train=False)
        return self._softmax(acts[-1])

    def epoch_order(self, n):
        return self.rng.permutation(n)


def build(cfg, n_features, n_classes, seed):
    backend = cfg.get("backend", "torch")
    if backend == "numpy":
        return NumpyMLP(n_features, n_classes, cfg, seed)
    return TorchMLP(n_features, n_classes, cfg, seed)
