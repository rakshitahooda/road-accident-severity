# Contributing to RoadLab

Thank you for your interest in RoadLab. This is an AI-assisted third-year computer science engineering study, expanding a Samatrix road accident severity exercise into a testable software project. Small, focused improvements are welcome.

## Setup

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

Open http://127.0.0.1:8000 for the interface and http://127.0.0.1:8000/docs for the API.

## Checks before opening a pull request

Run the checks that match your change and list the commands and results in the pull request description (see [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md)):

- `python -m pytest -q` for Python changes.
- `ruff check roadlab tests scripts` for style.
- `node --check web/app.js` for web script changes.
- Links, screenshots and examples affected by documentation changes.

## Data and evaluation safeguards

- Use synthetic or public sample inputs. Do not add personal or sensitive accident records, secrets or credentials.
- Do not use the locked test holdout to choose features, thresholds or models.
- If evaluation or model claims change, describe the split, metrics and limitations accurately. The dataset is downloaded separately; see [data notes](docs/DATA.md) and the [model card](docs/MODEL-CARD.md).

## Style

- Keep changes focused and small; explain behavior and documentation changes in the pull request.
- Follow the [RoadLab community code of conduct](CODE_OF_CONDUCT.md).

## Security concerns

Do not open a public issue for a vulnerability. Follow [SECURITY.md](SECURITY.md) to report it privately.
