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
    # Mix context and action templates so each verb occurs with multiple purposes.
    topics = [
        ("cancel", "my latest order"), ("void", "the purchase"),
        ("stop", "my order"), ("exchange", "these items"),
        ("swap", "my parcel"), ("replace", "my shirt"),
        ("update", "the shipping address"), ("change", "the destination"),
        ("redirect", "my delivery"), ("add", "one more item"),
        ("remove", "the book"), ("adjust", "the quantity"),
        ("change", "the payment method"), ("switch", "my card"),
        ("update", "the payment"), ("return", "my item"),
        ("refund", "the order"), ("send", "the goods back"),
    ]
    prefixes = ["I need to", "could you", "I would like to", "can you", "please", "kindly"]
    for j, (verb, obj) in enumerate(topics):
        action = f"{verb} {obj}"
        for prefix in prefixes:
            for suffix in ["as soon as possible", "right now", "instead", "for me"]:
                rows[f"{prefix} {action} {suffix}"] = j // 3
        for cue in ["could I", "may I", "am I allowed to", "tell me whether I can"]:
            rows[f"{cue} {action}"] = 6
        for cue in ["you shouldn't", "don't want you to", "I decided not to", "I won't"]:
            rows[f"{cue} {action}"] = 7
        for cue in ["unsure whether to", "thinking about whether to", "I might", "maybe"]:
            rows[f"{cue} {action}"] = 11
    # Collapse differing case/punctuation. Abort on ambiguous labels.
    cleaned = {}
    for text, label in rows.items():
        key = normalize(text)
        if key in cleaned and cleaned[key][1] != label:
            raise ValueError("Conflicting labels: " + text)
        cleaned[key] = (text, label)
    return list(cleaned.values())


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


def operating_point(raw, policy, temperature, guards, cost):
    probs = softmax(raw / temperature, axis=1)
    actual = np.array([y for _, y in policy])
    top = probs.argmax(1)
    curve = []
    for threshold in np.arange(25, 96, 5) / 100:
        propose = (top < 6) & (probs.max(1) >= threshold) & ~guards
        errors = int((propose & (top != actual)).sum())
        misses = int((~propose & (actual < 6)).sum())
        curve.append(dict(threshold=threshold, errors=errors, missed=misses,
                          loss=cost * errors + misses))
    return min(curve, key=lambda r: (r["loss"], r["errors"], r["threshold"])), curve


def train():
    train_rows = training()
    cal = list(examples("calibration"))
    policy = list(examples("policy"))
    distinct(train_rows, cal, policy)
    char, char_export = fit(train_rows, "char")
    word, word_export = fit(train_rows, "word")
    gates = subprocess.run(["node", "guards.cjs"], cwd=ROOT, check=True,
                           input=json.dumps([q for q, _ in policy]),
                           capture_output=True, text=True)
    guards = np.array(json.loads(gates.stdout))
    fits = []
    for w in [0, .25, .5, .75, 1]:
        raw = w * word(cal) + (1-w) * char(cal)
        truth = [i for _, i in cal]

        def nll(t):
            return log_loss(truth, softmax(raw / t, axis=1))

        temp = minimize_scalar(nll, bounds=(0.25, 4), method="bounded").x
        logits = w * word(policy) + (1-w) * char(policy)
        choices = {}
        for cost in (1, 2, 5, 10):
            choices[cost], _ = operating_point(logits, policy, temp, guards, cost)
        best, curve = operating_point(logits, policy, temp, guards, 2)
        fits.append(dict(wordWeight=w, temperature=temp, best=best, curve=curve, choices=choices,
                         calibrationLogLoss=[nll(1), nll(temp)]))
    winner = min(fits, key=lambda f: (f["best"]["loss"], f["best"]["errors"],
                                      f["calibrationLogLoss"][1]))
    w = winner["wordWeight"]
    model = dict(labels=LABELS, temperature=winner["temperature"], wordWeight=w,
                 threshold=winner["best"]["threshold"], choices=winner["choices"])
    if w > 0:
        model["word"] = word_export
    if w < 1:
        model["char"] = char_export
    summary = dict(train=len(train_rows), calibration=len(cal), policy=len(policy),
                   fits=fits, wordWeight=w, temperature=model["temperature"],
                   threshold=model["threshold"])
    print(summary["train"], w, winner["temperature"], winner["best"])
    return model, summary, char, word


def evaluate(model, summary, char, word):
    rows = []
    for line in (FIXTURES / "holdout.tsv").read_text().splitlines():
        label, q = line.split("\t")
        rows.append((q, LABELS.index(label)))
    distinct(training(), list(examples("calibration")), list(examples("policy")), rows)
    labels = [i for _, i in rows]
    w = model["wordWeight"]
    logits = w * word(rows) + (1-w) * char(rows)
    probs = softmax(logits / model["temperature"], axis=1)
    summary["testLogLoss"] = [log_loss(labels, softmax(logits, axis=1)), log_loss(labels, probs)]
    summary["classOrder"] = LABELS
    # Use the deployed JavaScript for final inference and all policy counts.
    payload = dict(char=char(rows).argmax(axis=1).tolist(), word=word(rows).argmax(axis=1).tolist(),
                   summary=summary,
                   reference=probs.tolist())
    subprocess.run(["node", "measure.cjs"], cwd=ROOT, check=True, input=json.dumps(payload), text=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    router, stats, *scorers = train()
    (OUT / "intent.json").write_text(json.dumps(router, separators=(",", ":")))
    if args.evaluate:
        evaluate(router, stats, *scorers)
