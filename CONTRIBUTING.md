# Contributing

Python 3.12+ (`pip install -e ".[dev]"`). Run local verification before opening a pull request:

```bash
ruff check src tests verification report post_mortem
python -m pytest -q tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```

Keep raw simulation dumps, control caches, and downloaded market data outside Git (`.gitignore` excludes `data/`, `*.csv.gz`, `*.npz`, `*.npy`, and `outputs/reproduction/`).
