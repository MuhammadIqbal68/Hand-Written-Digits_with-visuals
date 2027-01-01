"""Project yahan se chalta hai:  python main.py"""
import json
import webbrowser
from pathlib import Path

import numpy as np

from data import load_data, augment
from model import SIZES, create_model, loss_acc
from train import train

FOLDER = Path(__file__).resolve().parent


def main():
    rng = np.random.default_rng(0)             # seed: har baar same result

    # 1. data
    Xtr, Xte, ytr, yte = load_data()
    X_aug, y_aug = augment(Xtr, ytr)

    # 2. model
    W, b = create_model(rng)

    # 3. training
    snaps, losses, accs = train(W, b, X_aug, y_aug, Xtr, ytr, rng)

    # 4. test
    _, test_acc = loss_acc(Xte, yte, W, b)
    print(f"\nHeld-out test accuracy: {test_acc * 100:.1f}% on {len(yte)} digits")

    # 5. web page ke liye save karo
    model = {
        "sizes": SIZES,
        "snaps": snaps,
        "loss": [round(x, 5) for x in losses],
        "acc": [round(x, 4) for x in accs],
        "testAcc": round(test_acc * 100, 1),
        "test": {"X": np.round(Xte * 16).astype(int).tolist(), "y": yte.tolist()},
    }
    text = "window.MODEL=" + json.dumps(model, separators=(",", ":")) + ";"
    (FOLDER / "weights.js").write_text(text)
    print("Saved weights.js")

    # 6. UI kholo
    webbrowser.open((FOLDER / "index.html").as_uri())


if __name__ == "__main__":
    main()
