# The Cost of Learning to Trade

Read [the model specification](docs/model_spec.md) and [the mathematical appendix](docs/mathematical_appendix.md) before changing `src/trade_learning/`. Follow [the reproduction guide](REPRODUCING.md) for the affected claims.

- Preserve equations, pilot and test budgets, seed streams and observation boundaries. Keep theoretical bounds, numerical approximation and sampling uncertainty distinct.
- Keep the default Chebyshev grid for published runs. Use `--uniform-reference` for the separate grid check. Record the resolved protocol and control fingerprints. Smoke runs verify the workflow only.
- Separate synthetic and Bayes-adaptive findings from walk-forward market replay. Keep splits causal and test C++20 parity with Python. Retain curated JSON and CSV evidence in `results/`. Exclude downloads, control caches and regenerated runs.
- From the root with Python 3.12+ and the C++20 extension installed, run the offline checks before a pull request.

```sh
ruff check src tests verification report post_mortem setup.py
python -m pytest -q -W error tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```
