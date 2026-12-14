# RoadLab · Road Accident Severity

A reproducible machine-learning experiment with a working local web interface and a validated FastAPI service. Developed as an AI-assisted third-year computer-science engineering study, expanding the Samatrix road-accident exercise into a testable software project. This is not an MIT-endorsed project or a claim of unaided student authorship.

[![RoadLab checks](https://github.com/rakshitahooda/road-accident-severity/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/rakshitahooda/road-accident-severity/actions/workflows/checks.yml)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![RoadLab preview showing the local model response and evaluation metrics](docs/social-preview.png)

![RoadLab interface](docs/desktop.png)

![RoadLab mobile interface](docs/mobile.png)

## On this page

- [What makes this more than a notebook](#what-makes-this-more-than-a-notebook)
- [How it fits together](#how-it-fits-together)
- [Project guides](#project-guides)
- [Quick start](#quick-start)
- [Dependency files](#dependency-files)
- [Measured result](#measured-result)
- [API example](#api-example)
- [API endpoints](#api-endpoints)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Data, scope and attribution](#data-scope-and-attribution)
- [How to cite](#how-to-cite)
- [License](#license)

## What makes this more than a notebook

- A shared feature contract for training and inference; ten interpretable scene/vehicle inputs rather than casualty outcomes.
- Grouped train/validation/test splits keep identical input profiles together. Learned preprocessing is fitted only on training data.
- Majority baseline and three balanced classifiers, selected by validation macro-F1, not test accuracy.
- Per-class recall, confusion matrices, balanced accuracy, validation permutation importance and a validation-only fatal-miss audit; row- and profile-cluster bootstrap intervals.
- Grouped out-of-fold fatal-score cutoff exploration shows fatal-recall/false-alarm trade-offs without choosing a cutoff or touching the test holdout.
- Real local single/batch inference, strict input validation, OpenAPI documentation, responsive UI, automated tests and GitHub Actions.
- Dataset hash checks, exact dependency versions, saved experiment metadata, model card and reproducible training command.

## How it fits together

```mermaid
flowchart LR
    CSV["Reviewed CSV source"] --> HASH["Verify SHA-256"]
    HASH --> SPLIT["Grouped train / validation / test"]
    SPLIT --> FIT["Fit preprocessing and compare models"]
    FIT --> SELECT["Select on validation; lock test"]
    SELECT --> ART["Model, schema and metrics artifacts"]
    ART --> API["FastAPI metadata and batch prediction"]
    API --> UI["Responsive browser interface"]

    CODE["Python 3.11 / 3.12"] --> CI["GitHub Actions"]
    CI --> TESTS["Tests, lint and browser smoke check"]
    TESTS -. "rebuilds and checks" .-> ART
```

## Project guides

| If you want to... | Open... |
|---|---|
| Interpret the results and limitations | [Model card](docs/MODEL-CARD.md) |
| Understand the design and trade-offs | [Design decisions](docs/DESIGN.md) |
| Reproduce the checks | [Validation record](docs/VALIDATION.md) |
| Walk through a prediction and explain the work | [Learning guide](docs/LEARNING.md) |
| Check dataset scope and provenance | [Data notes](docs/DATA.md) |
| Understand how to contribute | [Contribution notes](docs/CONTRIBUTIONS.md) |

## Quick start

Use Python 3.11 or 3.12 and the commands for your shell.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-dev.txt
& $python -m roadlab.train
& $python -m pytest -q
& $python -m ruff check roadlab tests scripts
& $python -m uvicorn roadlab.api:app --host 127.0.0.1 --port 8000
```

### macOS / Linux

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m roadlab.train
python -m pytest -q
python -m ruff check roadlab tests scripts
python -m uvicorn roadlab.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** for the interface, or **http://127.0.0.1:8000/docs** for the API. Training downloads the reviewed public CSV mirror if missing, then verifies its SHA-256 before use. Raw data and serialized model are not committed. Training takes approximately a minute on the development machine; actual time varies. The ZIP release includes a trained model for convenience; only load joblib files you trust.

For the optional notebook, install `pip install -r requirements-notebook.txt`, then run `jupyter lab` and open `RoadLab.ipynb` from the repository root. Its cells call the same tested code rather than maintaining a second training implementation. It is supplied unexecuted; measured outputs are in `artifacts/metrics.json`.

## Dependency files

| File | Use it for |
|---|---|
| `requirements.txt` | Runtime only: pandas, NumPy, scikit-learn, joblib, FastAPI, uvicorn, pydantic and matplotlib, each pinned to an exact version. |
| `requirements-dev.txt` | Development: everything in `requirements.txt` plus pytest, httpx, ruff and Playwright for tests, linting and the browser smoke check. |
| `requirements-notebook.txt` | Optional notebook: everything in `requirements-dev.txt` plus JupyterLab and ipykernel. |

The Quick start commands install `requirements-dev.txt`, so one install covers training, tests, linting and the API. `pyproject.toml` repeats the same eight runtime pins as package metadata; keep the two lists in step when a version changes. CI installs `requirements-dev.txt`, trains the model, then runs pytest, ruff, a JavaScript syntax check and the Playwright browser smoke check on Python 3.11 and 3.12.

## Measured result

One fixed grouped experiment selected a balanced random forest:

| Candidate | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Majority class | 0.305 | 0.306 | 84.7% |
| Balanced logistic regression | 0.280 | 0.289 | 42.7% |
| Balanced decision tree | 0.339 | 0.331 | 52.8% |
| Balanced random forest | 0.408 | 0.442 | 73.1% |

A separate five-fold `StratifiedGroupKFold` compares candidates using only the 9,823 development rows (127 fatal-labelled rows). Folds keep identical ten-feature input profiles together; the 2,493-row final test holdout is excluded from every CV fit and score.

| Candidate | OOF fatal recall | Fatal rows caught | OOF macro-F1 |
|---|---:|---:|---:|
| Majority baseline | 0.0% | 0/127 | 0.305 |
| Balanced logistic regression | 49.6% | 63/127 | 0.282 |
| Balanced decision tree | 45.7% | 58/127 | 0.365 |
| Balanced random forest | 21.3% | 27/127 | 0.425 |

The forest leads on macro-F1, while logistic regression catches the most fatal rows; that is the clearest trade-off in this comparison. It remains exploratory because the earlier validation split selected the current model. Identical input profiles are not incident IDs, so the grouping cannot rule out the same real accident appearing across folds.

The selected model's test recall is **35.5% fatal**, **38.7% serious** and **79.4% slight**. It misses most fatal cases. Its macro-F1 95% intervals are **0.412-0.474** under stratified row resampling and **0.411-0.473** under a profile-cluster sensitivity bootstrap (300 resamples of 2,258 test profiles; none omitted a class). The clusters are identical input profiles, not known incident IDs, so this still cannot quantify incident-level, temporal/geographic or model-selection uncertainty. The majority baseline's apparently strong accuracy is exactly why accuracy alone is misleading. The selected model correctly classified **3 of 33 fatal-labelled validation rows** and missed 30 (19 predicted slight, 11 serious). Because this same split selected the model, the audit is exploratory, not an independent performance estimate and exposes only aggregate counts.

These results are not directly comparable with the earlier study implementation: the input set, grouping rule and holdout changed. The engineering upgrade is not a claim that accuracy universally improved.

![Grouped holdout evaluation](artifacts/evaluation.png)

## API example

```python
import json
import urllib.request

base = 'http://127.0.0.1:8000'
with urllib.request.urlopen(base + '/api/metadata') as response:
    example = json.load(response)['examples'][0]
payload = json.dumps({'records': [example]}).encode('utf-8')
request = urllib.request.Request(
    base + '/api/predict',
    data=payload,
    headers={'Content-Type': 'application/json'},
    method='POST',
)
with urllib.request.urlopen(request) as response:
    print(json.load(response))
```

This example uses only the Python standard library, so it works with the runtime requirements alone; no extra HTTP client needs to be installed.

`POST /api/predict` accepts 1-100 records. Every feature must be present; use `null` for unknown values. Unknown categories, invalid numeric ranges and extra fields are rejected. Responses contain a predicted class and uncalibrated class scores, not a clinically or operationally reliable risk estimate. No input is persisted by application code. The service deliberately binds to localhost in the documented command; it has no authentication and must not be exposed directly to the internet.

### API endpoints

| Endpoint | Returns |
|---|---|
| `GET /` | The web interface (`web/index.html`). |
| `GET /health` | `{"status": "ready"}` when the model artifacts load; HTTP 503 with a train-first message when they are missing. |
| `GET /api/metadata` | The schema, metrics and example records from `artifacts/`; HTTP 503 when the artifacts are missing. |
| `POST /api/predict` | One prediction per record (`label` plus per-class `scores`) with the uncalibrated-scores warning; HTTP 422 when a record is invalid. |
| `GET /static/...` | Static files from `web/`, mounted at `/static`. |

## Troubleshooting

- `503 Train the model first: python -m roadlab.train`: the saved artifacts are missing. Run `python -m roadlab.train` from the repository root, then start the API again.
- `503 Model artifacts missing`: the API started but `artifacts/model.joblib`, `artifacts/schema.json`, `artifacts/metrics.json` or `artifacts/examples.json` is missing or incomplete. Run training again and check that all four files exist in `artifacts/`.
- `Dataset checksum differs from the reviewed source snapshot`: the downloaded CSV does not match the reviewed snapshot. Delete the downloaded CSV, run `python -m roadlab.train` again to download a fresh copy, and do not edit the CSV by hand.
- Port 8000 is already in use: stop the other server using that port, or start RoadLab with a different port and open that address instead, for example `python -m uvicorn roadlab.api:app --host 127.0.0.1 --port 8001` and then open http://127.0.0.1:8001.
- `ModuleNotFoundError` for a dependency: reinstall the development requirements with `python -m pip install -r requirements-dev.txt` using the same Python interpreter that runs the tests and the API.

## Project structure

```text
roadlab/core.py     feature contract and input validation
roadlab/train.py    dataset integrity, grouped experiment, metrics and artifacts
roadlab/api.py      local inference and metadata API
web/               responsive, live model interface
scripts/check_ui.py browser smoke check helper used by CI
artifacts/         measured metrics, schema, training examples and charts
RoadLab.ipynb      guided reproducible experiment
tests/            contract, inference, failure and split-audit tests
docs/             model card, design notes, validation record, learning guide, data notes and contribution notes
```

## Data, scope and attribution

The supplied Samatrix material describes Addis Ababa police accident records from 2017-2020 and links to the [public CSV mirror](https://github.com/avikumart/Road-Traffic-Severity-Classification-Project/blob/main/RTA%20Dataset.csv). This repository independently implements the educational task; it does not redistribute Samatrix's proprietary submission sheet, course notebook or class roster. The mirror's original provenance and redistribution terms are not established here, so the dataset is downloaded separately rather than bundled or relicensed. See [data notes](docs/DATA.md).

Read the [model card](docs/MODEL-CARD.md), [design decisions](docs/DESIGN.md), and [learning guide](docs/LEARNING.md) before interpreting the demo. Participation follows the [RoadLab community code of conduct](CODE_OF_CONDUCT.md). To help improve RoadLab, read [CONTRIBUTING.md](CONTRIBUTING.md); to report a security concern privately, follow [SECURITY.md](SECURITY.md). This is retrospective classification of an already-recorded accident, not prediction of a crash, pre-crash severity forecasting, a production service or emergency triage. No independent temporal, geographic or prospective evaluation has been performed.

## License

The RoadLab source code in this repository is released under the [MIT License](LICENSE). The reviewed dataset is not bundled or relicensed here; see [Data, scope and attribution](#data-scope-and-attribution) before downloading it.

## How to cite

If you use RoadLab, please cite it from [`CITATION.cff`](CITATION.cff). That file records the project title, author and repository so citation tools can generate a consistent reference.

Built with Wabi assistance. Review, rerun and understand the implementation before presenting it; explain your own changes honestly and follow your institution's AI-use rules.
