# ToolRoute

Rank retail requests locally and inspect a simulated order change before confirming it. A character TF-IDF classifier with a no-action class reached **0.862 micro-F1** on 40 short requests, compared with 0.389 for the original scenario model. The demo uses a stricter validation cutoff that scored **0.565** on those same requests. The separate Sierra study below retains its original 0.614 score.

**[Try the live sandbox](https://ji-samarth.github.io/toolroute/)** · [Mobile view](assets/mobile.png) · [CI](https://github.com/Ji-samarth/toolroute/actions/workflows/tests.yml)

![Offline ranking](https://github.com/Ji-samarth/toolroute/actions/workflows/tests.yml/badge.svg)

Try “Change my shipping address”, choose a fictional destination, then confirm or reject. Compare with “What is my order status?” to see why an information request should not change anything.

![Live tool ranking and confirmation](assets/desktop.png)

## Browser pipeline

    English request → character 3–5 grams → TF-IDF → seven logistic scores
       → policy checks → abstain or choose one of six actions
       → validate synthetic arguments → confirm or reject → simulated JSON

Run `python -m http.server 8000 --directory docs` from the repository and open http://localhost:8000. For hosting, publish main /docs on GitHub Pages. No API key, server inference or LLM. The static client fetches model weights and results once. Requests stay in memory. Use fictional text only.

The original model learned from much longer scenario descriptions. Short commands often lack their contextual cues. The demo trains separately on 88 original examples including 28 no-action requests. The policy checks for possible negation, information requests and compounds using simple English patterns. These rules can miss phrasing or reject valid requests. Arguments come from a fixed menu, never from real account data. Confirming a preview for DEMO-1 only produces a JSON response.

## Short-query experiment

The challenge was frozen at dc82480 before training. Forty hand-written prompts include misspellings, paraphrases, 12 unsupported cases and four compounds. The 32 action labels include both alternatives for one ambiguous request. A top-one hit can receive partial credit on compounds. This small author-designed sample cannot establish real-world accuracy.

| Method | Micro-F1 | Macro-F1 | Precision | Recall | Coverage | Unsupported routed | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .389 | .388 | .350 | .438 | 100% | 12/12 | .232 |
| Linear SVM | .820 | .823 | .862 | .781 | 72.5% | 2/12 | .117 |
| Short logistic | .862 | .859 | .962 | .781 | 65% | 1/12 | .128 |
| Short logistic ≥ .60 | .565 | .540 | .929 | .406 | 35% | 1/12 | .131 |
| MiniLM nearest cosine | .767 | .757 | .821 | .719 | 70% | 2/12 | 21.745 |

The validation grid selected the highest tied micro-F1 cutoff on 12 independent prompts. It reduced coverage and precision on the challenge without reducing unsupported routing. The demo keeps this preselected operating point and adds explicit policy checks. Table scores exclude policy rules. Scores are uncalibrated. Timing covers individual Python CPU queries after model loading on Apple Silicon, one pass in file order.

[Confusion matrices](docs/results.json) count each actual label once against the top selection. Both axes use cancel, exchange, address, items, payment, return, no action. [Challenge labels](challenge.tsv) use indices 0–5 in that order, with a dash for no action.

After installing the original dependencies and preparing Sierra below, run `python study.py` to export the browser model. Run `python study.py --test` for the comparisons and `node test_rank.cjs` for browser ranking regression tests. To include optional embedding results, first install sentence-transformers in a separate environment with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 cached, then run `python semantic.py` there. It stores nearest training indices and timings locally. Recompute after any fixture change.

Next steps include independent human-written negatives, multilingual evaluation and confidence calibration on a larger validation split.

## Original scenario benchmark
## Run locally
Tested on Python 3.14. No paid services or keys.

    python3.14 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python prepare.py
    python -m unittest -v
    python route.py
    python compare.py
    python route.py "I need to change the shipping address on my pending order"

The star marks the highest score. Scores are uncalibrated. Try a lookup-only question to see why a human must review suggestions.
In the shipping example above the model incorrectly ranks an item change ahead of an address change. This short request differs from the long scripted training goals. Treat this as a failure case for future regression tests.

## Design
The source training actions only cover cancellation, exchange, return and modifications to items, shipping address or payment. Some test examples also contain lookup, escalation and other calls. Each target is the set of distinct training-vocabulary tools present in a scenario. Ignore order, duplicates, arguments and other calls. Keep all 115 test goals including 12 with no matching action. There are 136 positive goal/tool pairs. No identical goals span training and test, though templates can still overlap.

Fit word unigram and bigram TF-IDF on 500 training descriptions. Train six one-vs-rest logistic regressions with balanced class weights. Compare always predicting the most frequent training label, predicting the single top score and allowing multiple scores above a global cutoff. Select the cutoff on 20 development goals by micro-F1 over 0.05 to 0.95 in steps of 0.05. No test rows are used to fit parameters.

## Results on 115 test goals
| Strategy | Correct / suggested | Missed | Micro-F1 | Macro-F1 | Exact sets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Most frequent | 35 / 115 | 101 | 0.279 | 0.078 | 15 |
| Top score | 77 / 115 | 59 | 0.614 | 0.439 | 56 |
| Dev cutoff 0.20 | 113 / 300 | 23 | 0.518 | 0.451 | 15 |

Micro-F1 pools tool decisions. Macro-F1 weights each tool equally. The cutoff recovers more relevant tools but adds 187 false suggestions. Both learned strategies suggest actions on all 12 negative cases. Top-one is useful as a ranking baseline only. A next experiment would add explicit no-action training examples and evaluate abstention on fresh data. The small development split and only one positive payment-change test case limit conclusions.

This is a derived benchmark with privileged scenario instructions, not a score on the official interactive τ-bench. Do not compare it to agent success rates.

## Provenance
Sierra provides the fictional retail instructions and reference action lists under the MIT licence in LICENSE. Run `python prepare.py` online once to fetch three files at revision `59a200c6d575d595120f1cb70fea53cef0632f6b`, check SHA-256 and parse literal fields without executing upstream code. For offline preparation pass a local path to that revision's retail directory. Generated JSON stays outside Git. Codex generated the extraction, ranking, evaluation and tests, including the following extensions.

## When should the ranker abstain?

    training goals → TF-IDF → six binary models
    new goal → same vocabulary → highest score → suggestion or abstention

`compare.py` retains the original model and sweeps predefined minimum top scores. A hit means the suggested tool belongs to the reference set. Coverage counts goals that receive a suggestion. Micro-F1 includes misses on abstained goals.

| Minimum | Covered | Hit rate when covered | Unsupported routed | Micro-F1 |
|---|---:|---:|---:|---:|
| 0 | 115/115 | 77/115 (67.0%) | 12/12 | 0.6135 |
| 0.50 | 108/115 | 74/108 (68.5%) | 11/12 | 0.6066 |
| 0.75 | 62/115 | 53/62 (85.5%) | 2/12 | 0.5354 |
| 0.90 | 14/115 | 14/14 (100%) | 0/12 | 0.1867 |

Only 14 goals clear 0.90. The separate short-query snapshot in `test_short.py` illustrates why even this cutoff is risky. It abstains for “Book a flight” and correctly ranks cancellation for “Cancel my order”. It misroutes “Change my shipping address” to item edits and “What is my order status?” to cancellation. Passing tests preserve these observations, including two errors. Do not use these scores for authorization.

`mock.dispatch` is deliberately disconnected from predictions. It accepts a Preview for DEMO-1 and an explicit boolean confirmation. Only cancellation with an empty argument and shipping changes to Home or Office yield mock text. Everything else is refused. Run `python -m unittest -v test_short` to exercise the simulated cases.

## Acknowledgements

This Codex-assisted study adapts [Sierra τ-bench](https://github.com/sierra-research/tau-bench) under the included MIT license.
