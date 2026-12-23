# ToolRoute

Should an order change, or is the customer just asking a question? ToolRoute scores 12 intents, filters unsafe proposals and asks for confirmation before simulating one of six retail actions. On a 144-request development suite, **37 of 41 proposals were correct**. The balanced policy missed 35 of 72 requested actions. These synthetic cases informed revisions, so this is a regression result.

**[Try the sandbox](https://ji-samarth.github.io/toolroute/)** · [Mobile screenshot](assets/mobile.png) · [Reproduce](#reproduce) · [Evaluation data](docs/evaluation.json)

![Offline ranking](https://github.com/Ji-samarth/toolroute/actions/workflows/tests.yml/badge.svg)

Try “Please stop my order” and “I no longer want to cancel my order”. Inspect the top score and the policy decision separately. Change the mock argument, then confirm or reject. No account credentials or real orders are involved.

![ToolRoute classifier and simulated confirmation](assets/desktop.png)

## How a request becomes a proposal

    English text ─┬─ word 1–2 grams ─────── TF-IDF → logistic scores ──┐
                  └─ character 3–5 grams ── TF-IDF → logistic scores ──┘
                         ↓ weighted logits → temperature scaling
                     12 intents → six actions or six no-action categories
                         ↓ threshold + policy checks
                     decline with reason OR validate an argument
                         ↓ explicit preview and confirmation
                     simulated JSON receipt for DEMO-1

The [model](selective.py) learns cancellation, exchange, address change, item change, payment change and return. It also learns separate classes for inquiries, negations, completed actions, compounds, unsupported requests and ambiguous statements. The [browser policy](docs/policy.js) checks for an explicit change verb and screens for uncertainty, past actions, unsupported domains and multiple requests. Rules can overrule the top prediction. All scores and checks run on the device.

[The interface](docs/app.js) restricts arguments to a menu for each action. Editing the request invalidates a pending preview. Confirmation checks the current text, mode, argument and rendered payload. A rejection or completed simulation consumes the proposal. This is a local state machine. It has no LLM, order API, account access or server-side authorization.

## Evidence and trade-offs

The [144 probes](fixtures/holdout.tsv) contain 12 questions per class. They were frozen at f086fdd before fitting. The first deployment candidate is preserved at 222c004 with [first-pass results](fixtures/first-run.json). It proposed 29 actions, 25 correctly, including four false proposals on unsupported cases. After inspection, broader policy checks and training changes made the 144 prompts a **development suite**. No evaluation prompts were added as training rows. The data is synthetic and shares vocabulary across splits.

| Method | Precision | Recall | Micro-F1 | Macro-F1 | Coverage | Unsupported routed |
|---|---:|---:|---:|---:|---:|---:|
| Earlier raw character model | .408 | .681 | .510 | .505 | 83.3% | 58/72 |
| Word features | .696 | .764 | .729 | .730 | 54.9% | 20/72 |
| Character features | .690 | .681 | .685 | .687 | 49.3% | 19/72 |
| Blended model | .694 | .694 | .694 | .696 | 50.0% | 18/72 |
| Blend with balanced cutoff | .694 | .694 | .694 | .696 | 50.0% | 18/72 |
| Balanced policy | .902 | .514 | .655 | .645 | 28.5% | 2/72 |
| Cautious policy | 1.000 | .389 | .560 | .554 | 19.4% | 0/72 |

The word and character rows share labels, training examples, regularization and class weights. The earlier raw classifier used 88 examples and seven classes. It is a reference, not a controlled comparison. The word-only model had the highest micro-F1. The balanced cutoff alone made no difference here. Policy checks reduced false proposals but cut recall. The cautious result covers 28 examples and offers no guarantee on unseen inputs.

- **Data.** 2,410 normalized, deduplicated training phrases come from [seeds](fixtures/examples.txt), earlier affirmative examples and templated contrasts. Reuse of templates means these are not 2,410 independent customers. [Calibration](fixtures/calibration.txt) and [policy selection](fixtures/policy.txt) use 72 separate examples each. The code rejects normalized overlap between splits.
- **Selection.** Fit class-balanced logistic models with C=10. Sweep word weights from 0 to 1 in steps of .25. Minimize calibration log loss over temperatures from .25 to 4. Sweep score thresholds from .25 to .95 in steps of .05 after applying the same JavaScript guards used by the app. One wrong proposal costs two missed requests for the balanced policy. Ties favor fewer errors then a lower threshold within each curve. The winning blend uses 25% word logits and 75% character logits, temperature .528. Log loss on the 144 probes changed from 1.139 to 1.129. Scores can still be overconfident.
- **Decisions.** Balanced mode uses .25. Cautious mode holds the blend fixed and uses a 10:1 error cost, selecting .80. The hypothetical costs illustrate trade-offs. They do not represent money.
- **Measurement.** The [evaluator](measure.cjs) verifies browser scores against Python within 1e-9. Precision counts correct proposals among routed examples. Recall counts correct proposals among the 72 actionable requests. Macro-F1 averages over six actions. A wrong tool counts as both an extra prediction and a missed true label. A compound requires clarification. [Confusion matrices and errors](docs/evaluation.json) include a 12-class raw matrix and 7-class routing matrices with refusals collapsed into the last row and column.
- **Failure cases.** Balanced mode mistakes a request to reverse a charge for changing a payment method and treats adding a team member as adding an item. A request with two actions separated by a comma can slip through. The rules also block some valid requests. The next test should collect independently authored queries with varied dialects and measure per-class error rates and calibration under shifting demand.

## Reproduce

Use Python 3.14, Node 22 or newer and Chrome. Run from the repository root. The current classifier needs no external data. The original eight Python tests also require the Sierra preparation step below.

    python3.14 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v test_selective
    node test_policy.cjs
    OPENBLAS_NUM_THREADS=1 python selective.py --evaluate
    python -m http.server 8000 --bind 127.0.0.1 --directory docs

Open http://127.0.0.1:8000. In another terminal, run the following at the repository root.

    npm install --no-save --ignore-scripts playwright-core@1.55.0
    node test_browser.cjs

The browser suite checks 18 requests at two viewport widths, malformed input, preview tampering, confirmation, rejection and a failed model download. The demo itself has no JavaScript dependencies. GitHub Pages serves main /docs. Training rewrites docs/intent.json, and evaluation also rewrites docs/evaluation.json. Floating-point details can vary by platform. To serve the original checked-in app, skip the training command.

## Earlier benchmarks

These experiments are retained for reproducibility. They use different task definitions and cannot be directly compared with the 144-request suite.

## Short-query experiment

The challenge was frozen at dc82480 before training. Forty hand-written prompts include misspellings, paraphrases, 12 unsupported cases and four compounds. The 32 action labels include both alternatives for one ambiguous request. A top-one hit can receive partial credit on compounds. This small author-designed sample cannot establish real-world accuracy.

| Method | Micro-F1 | Macro-F1 | Precision | Recall | Coverage | Unsupported routed | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .389 | .388 | .350 | .438 | 100% | 12/12 | .232 |
| Linear SVM | .820 | .823 | .862 | .781 | 72.5% | 2/12 | .117 |
| Short logistic | .862 | .859 | .962 | .781 | 65% | 1/12 | .128 |
| Short logistic ≥ .60 | .565 | .540 | .929 | .406 | 35% | 1/12 | .131 |
| MiniLM nearest cosine | .767 | .757 | .821 | .719 | 70% | 2/12 | 21.745 |

The validation grid selected the highest tied micro-F1 cutoff on 12 independent prompts. It reduced coverage and precision on the challenge without reducing unsupported routing. The earlier demo used this preselected operating point and additional policy checks. Table scores exclude policy rules. Scores are uncalibrated. Timing covers individual Python CPU queries after model loading on Apple Silicon, one pass in file order.

[Confusion matrices](docs/results.json) count each actual label once against the top selection. Both axes use cancel, exchange, address, items, payment, return, no action. [Challenge labels](challenge.tsv) use indices 0–5 in that order, with a dash for no action.

After installing the original dependencies and preparing Sierra below, run `python study.py` to export the browser model. Run `python study.py --test` for the comparisons and `node test_rank.cjs` for browser ranking regression tests. To include optional embedding results, first install sentence-transformers in a separate environment with sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 cached, then run `python semantic.py` there. It stores nearest training indices and timings locally. Recompute after any fixture change.

Next steps include independent human-written negatives, multilingual evaluation and confidence calibration on a larger validation split.

## Original scenario benchmark

### Run the original ranker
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

### Design
The source training actions only cover cancellation, exchange, return and modifications to items, shipping address or payment. Some test examples also contain lookup, escalation and other calls. Each target is the set of distinct training-vocabulary tools present in a scenario. Ignore order, duplicates, arguments and other calls. Keep all 115 test goals including 12 with no matching action. There are 136 positive goal/tool pairs. No identical goals span training and test, though templates can still overlap.

Fit word unigram and bigram TF-IDF on 500 training descriptions. Train six one-vs-rest logistic regressions with balanced class weights. Compare always predicting the most frequent training label, predicting the single top score and allowing multiple scores above a global cutoff. Select the cutoff on 20 development goals by micro-F1 over 0.05 to 0.95 in steps of 0.05. No test rows are used to fit parameters.

### Results on 115 test goals
| Strategy | Correct / suggested | Missed | Micro-F1 | Macro-F1 | Exact sets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Most frequent | 35 / 115 | 101 | 0.279 | 0.078 | 15 |
| Top score | 77 / 115 | 59 | 0.614 | 0.439 | 56 |
| Dev cutoff 0.20 | 113 / 300 | 23 | 0.518 | 0.451 | 15 |

Micro-F1 pools tool decisions. Macro-F1 weights each tool equally. The cutoff recovers more relevant tools but adds 187 false suggestions. Both learned strategies suggest actions on all 12 negative cases. Top-one is useful as a ranking baseline only. A next experiment would add explicit no-action training examples and evaluate abstention on fresh data. The small development split and only one positive payment-change test case limit conclusions.

This is a derived benchmark with privileged scenario instructions, not a score on the official interactive τ-bench. Do not compare it to agent success rates.

## Provenance
Sierra provides the fictional retail instructions and reference action lists under the MIT licence in LICENSE. Run `python prepare.py` online once to fetch three files at revision `59a200c6d575d595120f1cb70fea53cef0632f6b`, check SHA-256 and parse literal fields without executing upstream code. For offline preparation pass a local path to that revision's retail directory. Generated JSON stays outside Git.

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

This study adapts [Sierra τ-bench](https://github.com/sierra-research/tau-bench) under the included MIT license.
