"""Training: backpropagation aur Adam optimizer."""
import numpy as np
from model import forward, loss_acc

EPOCHS = 45
BATCH = 64
LR = 3e-3
SNAP_EPOCHS = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 45]


def snapshot(epoch, W, b):
    """Is epoch ke weights ki copy (web page ke replay ke liye)."""
    return {"epoch": epoch,
            "W": [np.round(w, 4).flatten().tolist() for w in W],
            "b": [np.round(x, 4).tolist() for x in b]}


def train(W, b, X_aug, y_aug, Xtr, ytr, rng):
    # Adam ki memory
    mW = [np.zeros_like(w) for w in W]
    vW = [np.zeros_like(w) for w in W]
    mb = [np.zeros_like(x) for x in b]
    vb = [np.zeros_like(x) for x in b]

    first_loss, first_acc = loss_acc(Xtr, ytr, W, b)
    snaps, losses, accs = [snapshot(0, W, b)], [first_loss], [first_acc]
    t = 0

    for ep in range(1, EPOCHS + 1):
        idx = rng.permutation(len(X_aug))              # data shuffle
        for s in range(0, len(idx), BATCH):
            bi = idx[s:s + BATCH]
            a = forward(X_aug[bi], W, b)

            # error = prediction - sahi jawab
            delta = a[-1].copy()
            delta[np.arange(len(bi)), y_aug[bi]] -= 1
            delta /= len(bi)
            t += 1

            # backpropagation: aakhri layer se peeche ki taraf
            for l in (2, 1, 0):
                gW, gb = a[l].T @ delta, delta.sum(0)
                if l > 0:
                    delta = (delta @ W[l].T) * (a[l] > 0)

                # Adam update
                for P, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                    m[l] = 0.9 * m[l] + 0.1 * g
                    v[l] = 0.999 * v[l] + 0.001 * g * g
                    P[l] -= LR * (m[l] / (1 - 0.9 ** t)) / (np.sqrt(v[l] / (1 - 0.999 ** t)) + 1e-8)

        lo, ac = loss_acc(Xtr, ytr, W, b)
        losses.append(lo)
        accs.append(ac)
        if ep in SNAP_EPOCHS:
            snaps.append(snapshot(ep, W, b))
        if ep % 5 == 0:
            print(f"epoch {ep:2d}  loss {lo:.4f}  train acc {ac * 100:.1f}%")

    return snaps, losses, accs
