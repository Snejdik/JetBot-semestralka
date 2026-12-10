# -*- coding: utf-8 -*-
"""Trénink klasifikátoru gest nad body kostry (malá síť MLP). numpy + torch; funguje v Colabu i na JetBotu (torch 1.7).

Notebook 06 v Colabu volá tyhle funkce, takže jdou otestovat i bez něj (test_pose_train.py).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pose_features as pf


def swap_vector(classes):
    """Při zrcadlení se třídy arm_left a arm_right prohodí, ostatní zůstanou."""
    return [classes.index(pf.SWAP_LABELS[c]) if c in pf.SWAP_LABELS and pf.SWAP_LABELS[c] in classes else i
            for i, c in enumerate(classes)]


def augment(x, y, swap, p_mirror=0.5, rot_deg=10.0, scale=0.15, noise=0.03, p_drop=0.05):
    """Augmentace na úrovni příznaků (B, NFEAT): zrcadlení (s prohozením tříd), malá rotace, změna měřítka,
    šum polohy a občasné vypadnutí lokte / zápěstí / boků (síť je někdy nenajde)."""
    B = x.shape[0]
    pts = x.view(B, pf.NPTS, 3).clone()
    mir = torch.rand(B) < p_mirror
    flipped = pts[:, pf.MIRROR, :].clone()
    flipped[:, :, 0] = -flipped[:, :, 0]
    pts = torch.where(mir[:, None, None], flipped, pts)
    y = torch.where(mir, swap[y], y)
    ang = (torch.rand(B) * 2 - 1) * math.radians(rot_deg)
    c, s = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
    px, py = pts[:, :, 0].clone(), pts[:, :, 1].clone()
    k = (1.0 + (torch.rand(B, 1) * 2 - 1) * scale)
    pts[:, :, 0] = (c * px - s * py) * k
    pts[:, :, 1] = (s * px + c * py) * k
    present = (pts[:, :, 2] > 0).float()
    pts[:, :, :2] += torch.randn(B, pf.NPTS, 2) * noise * present[:, :, None]
    drop = torch.rand(B, pf.NPTS) < p_drop
    drop[:, :2] = False                                       # ramena jsou vždy vidět (jinak tělo není nalezeno)
    pts[drop] = 0.0
    return pts.view(B, -1), y


def _smoothed_ce(logits, y, weight, eps):
    logp = F.log_softmax(logits, dim=1)
    nll = F.nll_loss(logp, y, weight=weight)
    return (1 - eps) * nll + eps * (-logp.mean(dim=1)).mean()


def train(X, y, classes, epochs=60, batch=128, lr=2e-3, wd=1e-4, eps=0.05, seed=42, device=None, verbose=True,
          X_val=None, y_val=None, min_steps=800):
    """Natrénuje MLP. Vrací (model na CPU, historie). Bez výběru epochy podle val (žádný únik informací).
    min_steps: u malé sady dat se počet epoch zvýší, aby bylo aspoň tolik kroků optimalizace (jinak by zůstala nedotrénovaná)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    n = len(classes)
    model = pf.make_model(n).to(device)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    counts = np.bincount(np.asarray(y), minlength=n).astype(np.float32)
    w = torch.from_numpy(counts.sum() / (n * np.maximum(counts, 1.0))).to(device)
    swap = torch.tensor(swap_vector(classes), dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = max(1, int(math.ceil(len(Xt) / float(batch))))
    if epochs * steps < min_steps:
        epochs = int(math.ceil(min_steps / float(steps)))
        if verbose:
            print('malá sada dat: epoch zvýšeno na %d (aspoň %d kroků)' % (epochs, min_steps))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    hist = {'loss': [], 'train_acc': [], 'val_acc': []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot, ok, cnt = 0.0, 0, 0
        for i in range(steps):
            idx = perm[i * batch:(i + 1) * batch]
            xb, yb = augment(Xt[idx], yt[idx], swap)
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = _smoothed_ce(out, yb, w, eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
            ok += int((out.argmax(1) == yb).sum())
            cnt += len(idx)
        hist['loss'].append(tot / cnt)
        hist['train_acc'].append(ok / float(cnt))
        if X_val is not None and len(X_val):
            hist['val_acc'].append(accuracy(model, X_val, y_val))
        if verbose and (ep % 10 == 9 or ep == epochs - 1):
            print('epocha %3d  loss %.3f  train %.3f%s' % (ep + 1, hist['loss'][-1], hist['train_acc'][-1],
                  ('  val %.3f' % hist['val_acc'][-1]) if hist['val_acc'] else ''))
    return model.cpu().eval(), hist


def predict_proba(model, X):
    model.eval()
    dev = next(model.parameters()).device                    # model může být na GPU (Colab s GPU), vstup musí za ním
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(dev)
        return F.softmax(model(x), dim=1).cpu().numpy()


def accuracy(model, X, y):
    if len(X) == 0:
        return float('nan')
    model.eval()
    return float((predict_proba(model, X).argmax(1) == np.asarray(y)).mean())


def split_by_batch(D, every=4):
    """Rozdělení bez úniku: celé dávky (série snímků v jedné situaci) jdou buď do tréninku, nebo do testu.
    Z každé třídy jde do testu každá `every`-tá dávka. (Nezávislý člověk to nenahradí.)"""
    val = np.zeros(len(D['y']), dtype=bool)
    for ci in range(len(D['classes'])):
        batches = sorted(set(D['batch'][D['y'] == ci]))
        for j, b in enumerate(batches):
            if every and (j % every == every - 1):
                val |= (D['batch'] == b)
    return ~val, val
