# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Checks (the same as CI)

```bash
ruff check . && ruff format --check .
mypy src
pytest --cov=src/visionai          # fails under 90 % coverage
pip-audit --skip-editable
sh scripts/train.sh                # the training job on the synthetic archive
```

The test suite never downloads EuroSAT: it trains small models on the synthetic archive once
per session (`tests/conftest.py`) and exercises the API and the UI against those bundles.

## Conventions

* **Serving code must not import PyTorch.** `images`, `preprocess`, `features`, `inference`,
  `bundle`, `evaluation`, `api` and `ui` run in an image without it;
  `test_the_api_never_imports_pytorch` enforces this.
* **One preprocessing path.** Anything that changes how pixels reach a model goes in
  `Preprocessing` and is stored in the bundle — never in a training-only or serving-only
  helper.
* **Numbers in documentation come from runs.** Copy them from `docs/results/` or a
  `runs/<name>/report.json`; say where a number came from (EuroSAT vs synthetic, which
  machine).
* **No secrets in the repository.** Use `.env` (git-ignored) and the `*.example` files for
  placeholders.
* Commits follow [Conventional Commits](https://www.conventionalcommits.org/).

## Reproducing the published results

```bash
visionai download     # EuroSAT RGB, SHA-256 verified
visionai prepare      # manifest: hashes, near-duplicate groups, split (seed 42)
visionai train baseline
visionai train mobilenet
visionai train cnn
visionai report       # docs/results/leaderboard.{json,md}
```

Training runs on the CPU and uses half the logical cores by default (`--threads` to change).
CNN and MobileNet results can differ slightly across machines and library versions; the
published numbers state where they were measured.
