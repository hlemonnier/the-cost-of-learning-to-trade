# The Cost of Learning to Trade

Read [the model specification](docs/model_spec.md) and [the mathematical appendix](docs/mathematical_appendix.md) before changing `src/trade_learning/`. Preserve equations, numerical conventions, seeds and data provenance.

Distinguish theoretical bounds, numerical approximations and sampling uncertainty. Report synthetic control results separately from out-of-sample market replay. Keep the walk-forward splits causal and verify C++20 replay against the Python reference.

Use [the reproduction guide](REPRODUCING.md) to check the affected claims. Retain the JSON and CSV evidence in `results/` where appropriate. Keep market downloads, large caches and regenerated runs out of Git.

Run the offline checks from the repository root with Python 3.12 or later.

```sh
ruff check src tests verification report setup.py
python -m pytest -q -W error tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```
