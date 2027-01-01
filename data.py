"""Dataset load karna, train/test mein baantna aur augmentation."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_data():
    d = load_digits()                      # 1797 images, har image 8x8
    X = d.data / 16.0                      # pixels 0..16 ko 0..1 banao
    y = d.target                           # sahi jawab (0 se 9)
    # 80% training, 20% testing
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=1)


def augment(X, y):
    """Har image ko 1 pixel right, left, neeche, upar khiska kar nayi images banao."""
    imgs = X.reshape(-1, 8, 8)
    outX, outY = [imgs], [y]
    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        s = np.roll(imgs, (dy, dx), (1, 2))
        # jo pixel ghoom kar doosri side aa gaye, unhe khali (0) karo
        if dx == 1:
            s[:, :, 0] = 0
        if dx == -1:
            s[:, :, -1] = 0
        if dy == 1:
            s[:, 0, :] = 0
        if dy == -1:
            s[:, -1, :] = 0
        outX.append(s)
        outY.append(y)
    return np.concatenate(outX).reshape(-1, 64), np.concatenate(outY)
