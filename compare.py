"""Fixed confidence cutoffs, independent of dev and test performance."""
import numpy as np
from route import fit, metrics, read, truth


def select(scores, cutoff):
    chosen = scores.argmax(axis=1)
    return np.where(scores.max(axis=1) >= cutoff, chosen, -1)


if __name__ == "__main__":
    enc, vec, model, _ = fit()
    rows = read("test")
    scores = model.predict_proba(vec.transform(r["goal"] for r in rows))
    y = truth(rows, enc)
    for cutoff in (0, .5, .75, .9):
        choices = select(scores, cutoff)
        keep = choices >= 0
        predictions = np.zeros_like(y)
        predictions[keep, choices[keep]] = 1
        result = metrics(y, predictions)
        hit = result["correct"] / keep.sum() if keep.any() else float("nan")
        print(cutoff, "coverage", keep.mean().round(3), "conditional hit", round(hit, 3),
              "unsupported routed", int(keep[y.sum(axis=1) == 0].sum()), result)
