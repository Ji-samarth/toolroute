"""Train and export selective multiclass routing. Holdout evaluation is opt-in."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.linear_model import LogisticRegression

LABELS = "cancel exchange address items payment return inquiry negated completed compound other ambiguous".split()
ROOT = Path(__file__).parent
FIXTURES = ROOT / "fixtures"
OUT = ROOT / "docs"


def examples(name):
    for line in (FIXTURES / f"{name}.txt").read_text().splitlines():
        label, *phrases = line.split("|")
        for text in phrases:
            yield text, LABELS.index(label)


def training():
    base = list(examples("examples"))
    rows = dict(base)
    for i, line in enumerate((ROOT / "requests.txt").read_text().splitlines()):
        # Only reuse affirmative examples. The old no-action bin has no sublabels.
        if i < 6:
            rows.update((phrase, i) for phrase in line.split("|"))
    actions = [text for text, i in rows.items() if i < 6]
    for j, text in enumerate(actions):
        # Context contrasts around the same action, including multi-action inputs.
        for prefix in ["could you please ", "I want you to ", "please ", "can you "]:
            rows[prefix + text] = rows[text]
        rows[["don't ", "never ", "do not ", "I no longer want to ", "I don't want to "][j % 5] + text] = 7
        rows[["can I ", "how can I ", "is there a fee to ", "what does it cost to "][j % 4] + text] = 6
        rows[text + [" and ", " or ", " then ", " plus "][j % 4] + actions[(j + 35) % len(actions)]] = 9
    for verb in ["cancelled", "changed", "edited", "modified", "voided", "returned", "replaced", "swapped", "updated", "refunded", "removed"]:
        for obj in ["the order", "my purchase", "my item", "it", "the package"]:
            rows[f"I already {verb} {obj}"] = 8
            rows[f"{obj} has been {verb}"] = 8
            rows[f"was {obj} {verb}"] = 6
    return list(rows.items())


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def distinct(*sets):
    seen = set()
    for rows in sets:
        current = {normalize(q) for q, _ in rows}
        if seen & current:
            raise ValueError(f"Repeated prompts: {seen & current}")
        seen |= current


def fit(rows, analyzer):
    queries, labels = zip(*rows)
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=(3, 5) if analyzer == "char" else (1, 2))
    model = LogisticRegression(C=10, class_weight="balanced", max_iter=500)
    model.fit(vec.fit_transform(queries), labels)

    def scores(samples):
        return model.decision_function(vec.transform(q for q, _ in samples))

    # Keep vocabulary order explicit. JS enumerates integer-like object keys first.
    export = dict(terms=vec.get_feature_names_out().tolist(), idf=vec.idf_.tolist(),
                  weights=model.coef_.T.tolist(), intercept=model.intercept_.tolist())
    return scores, export


def operating_point(raw, policy, temperature):
    probs = softmax(raw / temperature, axis=1)
    actual = np.array([y for _, y in policy])
    top = probs.argmax(1)
    curve = []
    for threshold in np.arange(25, 96, 5) / 100:
        propose = (top < 6) & (probs.max(1) >= threshold)
        errors = int((propose & (top != actual)).sum())
        misses = int((~propose & (actual < 6)).sum())
        curve.append(dict(threshold=threshold, errors=errors, missed=misses,
                          loss=5 * errors + misses))
    return min(curve, key=lambda r: (r["loss"], r["errors"], r["threshold"])), curve


def train():
    train_rows = training()
    cal = list(examples("calibration"))
    policy = list(examples("policy"))
    distinct(train_rows, cal, policy)
    char, export = fit(train_rows, "char")
    raw = char(cal)
    y = [i for _, i in cal]
    objective = lambda t: log_loss(y, softmax(raw / t, axis=1))
    temp = minimize_scalar(objective, bounds=(0.25, 4), method="bounded").x
    best, curve = operating_point(char(policy), policy, temp)
    model = dict(**export, labels=LABELS, temperature=temp, threshold=best["threshold"])
    summary = dict(train=len(train_rows), calibration=len(cal), policy=len(policy), curve=curve,
                   temperature=temp, threshold=best["threshold"],
                   calibrationLogLoss=[objective(1), objective(temp)])
    print(summary["train"], temp, best, summary["calibrationLogLoss"])
    return model, summary, char


def evaluate(model, summary, char):
    rows = []
    for line in (FIXTURES / "holdout.tsv").read_text().splitlines():
        label, q = line.split("\t")
        rows.append((q, LABELS.index(label)))
    distinct(training(), list(examples("calibration")), list(examples("policy")), rows)
    word, _ = fit(training(), "word")
    labels = [i for _, i in rows]
    logits = char(rows)
    probs = softmax(logits / model["temperature"], axis=1)
    summary["testLogLoss"] = [log_loss(labels, softmax(logits, axis=1)), log_loss(labels, probs)]
    summary["classOrder"] = LABELS
    # Use the deployed JavaScript for final inference and all policy counts.
    payload = dict(word=word(rows).argmax(axis=1).tolist(), summary=summary,
                   reference=probs.tolist())
    subprocess.run(["node", "measure.cjs"], cwd=ROOT, check=True, input=json.dumps(payload), text=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    router, stats, scorer = train()
    (OUT / "intent.json").write_text(json.dumps(router, separators=(",", ":")))
    if args.evaluate:
        evaluate(router, stats, scorer)
