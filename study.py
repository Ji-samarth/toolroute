"""Train on short requests. Select a rejection threshold on validation only."""
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
from sklearn.metrics import precision_score, recall_score
from sklearn.svm import LinearSVC
from route import fit, TfidfVectorizer, LogisticRegression, metrics


def split(name):
    rows = [r.split("\t") for r in Path(name+".tsv").read_text().splitlines()]
    return [q for _, q in rows], np.array([[int(str(i) in t) for i in range(6)] for t, _ in rows])


def predict(prob, threshold):
    label = prob.argmax(1)
    return np.eye(7, dtype=int)[np.where(prob.max(1) >= threshold, label, 6), :6]


def main():
    examples = [(q, i) for i, line in enumerate(Path("requests.txt").read_text().splitlines())
                for q in line.split("|")]
    texts, labels = zip(*examples)
    dev, truth = split("validation")
    assert not set(dev).intersection(texts)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    x = vec.fit_transform(texts)
    model = LogisticRegression(C=10, class_weight="balanced").fit(x, labels)
    prob = model.predict_proba(vec.transform(dev))
    grid = [.2, .25, .3, .35, .4, .45, .5, .55, .6]
    threshold = max(grid, key=lambda t: (metrics(truth, predict(prob, t))["micro_f1"], t))
    print("validation", threshold, metrics(truth, predict(prob, threshold)))
    export = dict(terms=dict(zip(vec.get_feature_names_out(), vec.idf_)),
                  weights=model.coef_.tolist(), intercept=model.intercept_.tolist(),
                  threshold=threshold)
    Path("docs/model.json").write_text(json.dumps(export, separators=(",", ":")))
    if "--test" not in sys.argv:
        return
    queries, y = split("challenge")
    assert not set(queries).intersection([*texts, *dev])
    _, base, original, _ = fit()
    svm = LinearSVC(class_weight="balanced").fit(x, labels)
    report = {}

    def record(name, preds, times):
        counts = metrics(y, preds)
        counts.update(precision=precision_score(y, preds, average="micro", zero_division=0),
                      recall=recall_score(y, preds, average="micro"),
                      coverage=float(preds.any(1).mean()),
                      unsupported=int(preds[~y.any(1)].sum()),
                      median_ms=round(float(np.median(times)), 3))
        # Row and column 6 represent no action. Compounds contribute one row per label.
        table = np.zeros((7, 7), int)
        for actual, selected in zip(y, preds):
            table[np.where(actual)[0].tolist() or [6], selected.argmax() if selected.any() else 6] += 1
        print(name, counts)
        report[name] = dict(**counts, confusion=table.tolist())

    for name, fn in [
        ("Original", lambda q: np.eye(6, dtype=int)[original.predict_proba(base.transform([q])).argmax()]),
        ("Linear SVM", lambda q: np.eye(7, dtype=int)[svm.predict(vec.transform([q]))[0], :6]),
        ("Short logistic", lambda q: predict(model.predict_proba(vec.transform([q])), 0)[0]),
        ("With cutoff", lambda q: predict(model.predict_proba(vec.transform([q])), threshold)[0]),
    ]:
        times, preds = [], []
        for q in queries:
            start = perf_counter()
            preds.append(fn(q))
            times.append(1000 * (perf_counter() - start))
        record(name, np.array(preds), times)
    if Path("data/semantic.npz").exists():
        with np.load("data/semantic.npz") as sim:
            record("MiniLM cosine", np.eye(7, dtype=int)[np.array(labels)[sim["indices"]], :6], sim["times"])
    Path("docs/results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
