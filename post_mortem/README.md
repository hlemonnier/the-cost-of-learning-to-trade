# Unused data do not test the simulator

Four backtest gains that I published on 8 December 2026 did not last. The paper takes them apart, then runs eight ordinary
checks on them and on three results that held: [paper.md](paper.md), or [paper.pdf](paper.pdf).

The first case is the fill bug of this repository, corrected in version `c413237`. The others come from
[microstructure-alpha-lab](https://github.com/hlemonnier/microstructure-alpha-lab),
[Crypto-Premium-Regime-Gating](https://github.com/hlemonnier/Crypto-Premium-Regime-Gating) and
[premia-lab](https://github.com/hlemonnier/premia-lab).

| Path | Contents |
|---|---|
| [PROTOCOL.md](PROTOCOL.md), [battery.py](battery.py) | The eight checks, frozen before any was computed. `sha256sum -c FROZEN_SHA256.txt` shows that they did not change |
| [cases/](cases/) | One folder per case. `run.py` writes `results/<case>.json` |
| [matrix.py](matrix.py), [robustness.py](robustness.py) | The comparison of all claims, and the exploratory tests that came after a first review |
| [results/](results/) | Every number that the scripts give to the paper |
| [paper.template.md](paper.template.md), [build.py](build.py), [figures.py](figures.py) | The text with `{{file>key\|format}}` in place of the numbers, and the scripts that fill it and draw the figures |

The result files keep the first label of each claim. Three became "unclear" after the review, and `matrix.py` holds the final ones.

## Rebuild the paper from the results

It takes about a minute, in the environment of this repository (`pip install -e ".[dev]" typst`), with its full Git history.

```sh
cd post_mortem
python matrix.py
python robustness.py
python figures.py
python build.py
```

## Rebuild the results from public data

Clone the other repositories beside this one, and install `requirements.txt` with Python 3.12 and `uv`. The downloads and the clones of old commits
go to `work/` and `data/`, which Git ignores.

| Case | Command, from `post_mortem/` | From nothing |
|---|---|---|
| Order queue, M3 and M4 | `python cases/queue_fill/run.py` | 1 h 20, 25.7 GB downloaded |
| Order queue, fills of M5 | `work/queue_venv/bin/python -I cases/queue_fill/m5_fills.py work/queue_switch work/queue_cache work/queue_cache/oos.json BTCUSDT results/m5_fills_BTCUSDT.csv`, then ETHUSDT and SOLUSDT | after the line above, not timed |
| Study F | `python cases/study_f/run.py` | under a minute, once its two inputs exist (below) |
| SOL rebound | `python cases/study_g/run.py <clone at 38d4672> <download folder>`, in that clone's environment | not timed |
| USDC against USDT | `python cases/cross_quote/run.py` | 1 h, 503 MB downloaded |
| 49 industries | `python cases/premia_kf49/run.py --simulate` | 45 min of processor time, 30 MB downloaded |

Study F reads the window files of `scripts/replicate_study_f.py` in microstructure-alpha-lab, from `data/study_f_windows/`, and the
output of `rerun_published.py`, from `work/f_replay/published.json`. The first step takes hours.
