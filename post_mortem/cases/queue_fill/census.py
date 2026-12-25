"""Every claim of the README that a strategy or method earns, improves or beats something, and what became of it.

The status follows one rule. The deciding evidence is the holdout when it covers the claim, else the later recomputation.
- failed: the recomputed value or the holdout has the other sign, or the holdout's 95% interval includes zero
- weaker: same sign, but the interval of the deciding evidence lies entirely below the published value
- held: anything else
- untested: no later evidence exists
"""

from __future__ import annotations

import subprocess
from typing import Any

import pandas as pd
from scipy import stats

from analysis import B3, CORRECTED, M1, M3, M4, M5, REPOSITORY, Replays, committed, committed_json
from battery import newey_west_t

Json = dict[str, Any]
FIRST = "49041b9"


def interval(mean: float, t: float, days: int) -> list[float]:
    half = stats.t.ppf(0.975, days - 1) * abs(mean / t)
    return [mean - half, mean + half]


def status(published: float, later: list[float], ci: list[float] | None) -> str:
    """`later` holds the recomputed value and the holdout value, in that order, when they exist."""
    if not later:
        return "untested"
    if any(value * published <= 0 for value in later) or (ci and ci[0] <= 0 <= ci[1]):
        return "failed"
    return "weaker" if ci and max(ci) < published else "held"


class Census:
    def __init__(self, replays: Replays) -> None:
        self.replays = replays
        self.now = committed_json(CORRECTED, "results/market/multi_regime_summary.json")
        self.cells = pd.DataFrame(committed_json(CORRECTED, "results/market/breakeven_frontier.json")["cells"])
        self.old_cells = pd.DataFrame(committed_json(FIRST, "results/market/breakeven_frontier.json")["cells"])
        self.simulated = {
            r["name"]: r for r in committed_json(CORRECTED, "results/bayes_adaptive/phase_boundary_monte_carlo.json")
        }
        self.readme = {c: committed(c, "README.md") for c in (FIRST, CORRECTED)}
        self.dates = {c: self.commit_date(c) for c in self.readme}
        self.rows: list[Json] = []

    @staticmethod
    def commit_date(commit: str) -> str:
        command = ["git", "-C", str(REPOSITORY), "show", "-s", "--format=%cs", commit]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    def add(
        self, claim: str, quote: str, published: float, later: list[float], ci: list[float] | None, evidence: str,
        *, commit: str = FIRST, engine: str = "none", verdict: str | None = None,
    ) -> None:
        if quote not in self.readme[commit]:
            raise ValueError(f"not in the README at {commit}: {quote}")
        self.rows.append(
            {
                "claim": claim, "quote": quote, "commit": commit, "date": self.dates[commit], "published": published,
                "later_values": later, "later_ci95": ci, "status": verdict or status(published, later, ci),
                "evidence": evidence, "simulator_behind_it": engine,
            }
        )

    def mean(self, strategy: str, where: str) -> tuple[float, list[float]]:
        row = next(s for s in self.now["holdout"][where]["portfolio"] if s["strategy"] == strategy)
        return row["mean_net_pnl_bps_day"], [row["ci95_low_bps_day"], row["ci95_high_bps_day"]]

    def study(self, strategy: str, where: str) -> float:
        return next(s for s in self.now[f"portfolio_oos_{where}"] if s["strategy"] == strategy)["mean_net_pnl_bps_day"]

    def difference(self, a: str, b: str) -> tuple[list[float], list[float]]:
        def pick(rows: list[Json], scope: str) -> Json:
            return next(r for r in rows if (r["strategy_a"], r["strategy_b"], r["scope"]) == (a, b, scope))

        study = pick(self.now["paired_contrasts"], "portfolio_all_conservative")
        held = pick(self.now["holdout"]["conservative"]["paired_contrasts"], "holdout_conservative")
        return [study["mean_diff_bps_day"], held["mean_diff_bps_day"]], [held["ci95_low_bps_day"], held["ci95_high_bps_day"]]

    def front_cell(self, latency: int, fee: float) -> pd.Series:
        c = self.cells
        return c[(c.strategy == M4) & (c.fill_model == "optimistic") & (c.latency_ms == latency) & (c.maker_fee_bps == fee)].iloc[0]

    def market(self) -> None:
        front = "front-of-queue fills, where the error is large"
        back = "back-of-queue fills, where the error is small"
        for name, quote, published in (
            (M4, "**`M4_AsymSkewLeadLagHMM_CJ`** | **-127.96** | **5.08** | **4,094.7** | -1.072 | **+314.61**", 314.61),
            (M3, "`M3_LeadLagHMM_CJ` | -174.35 | 7.39 | 5,579.4 | -1.029 | **+192.06**", 192.06),
        ):
            value, ci = self.mean(name, "optimistic")
            self.add(
                f"{name[:2]} earns from the front of the queue", quote, published, [self.study(name, "optimistic"), value],
                ci, "corrected engine on the same 32 days, then on the 32 holdout days", engine=front,
            )
        c = self.cells[(self.cells.fill_model == "optimistic") & (self.cells.maker_fee_bps == 0)]
        c = c[c.strategy.isin((M3, M4))]
        self.add(
            "M3 and M4 are positive at every latency without a rebate",
            "`M3` and `M4` cross cleanly positive across all latencies `0–100 ms` even at `0.0 bps` zero rebate",
            12, [int((c.mean_net_pnl_bps_day > 0).sum())], None, "positive cells out of 12, corrected frontier", engine=front,
        )
        for quote, fee, published in (
            ("(`M4 @ 5ms 0bp`: **`+0.364 bps/not` / `+328.95 bps/d`**", 0.0, 328.95),
            ("at `-0.5 bps` VIP rebate: **`+0.864 bps/not` / `+781.01 bps/d`**", -0.5, 781.01),
        ):
            cell = self.front_cell(5, fee)
            self.add(
                f"M4 at 5 ms and {fee:g} bps earns", quote, published, [cell.mean_net_pnl_bps_day],
                [cell.ci95_low_bps_day, cell.ci95_high_bps_day], "same cell of the corrected frontier", engine=front,
            )
        regimes = [
            next(s for s in rows if s["strategy"] == M4)["mean_net_pnl_bps_day"]
            for rows in self.now["by_regime_oos_optimistic"].values()
        ]
        self.add(
            "M4 is positive in all three regimes",
            "positive across all three regimes: Crash `+233.7`, Trend/Squeeze `+291.3`, Calm `+342.7 bps/d`",
            3, [sum(v > 0 for v in regimes)], None, f"corrected regime means {[round(v, 2) for v in regimes]}", engine=front,
        )
        key = ["strategy", "fill_model", "latency_ms", "maker_fee_bps"]
        both = self.old_cells.merge(self.cells, on=key, suffixes=("_then", "_now"), validate="1:1")
        then, now = both.mean_net_pnl_bps_day_then > 0, both.mean_net_pnl_bps_day_now > 0
        self.add(
            "Positive cells of the frontier", "`breakeven_frontier.json`, 60/192 positive cells",
            int(then.sum()), [int(now.sum())], None,
            f"the same {len(both)} cells in the corrected frontier. The count hides a swap: {(then & ~now).sum()} cells turned "
            f"negative, all front-of-queue, the 12 zero-fee cells of M3 and M4 among them; {(now & ~then).sum()} turned "
            "positive, all back-of-queue with a rebate of 1 bps", engine="both", verdict="weaker",
        )
        for a, b, quote, published in (
            (M1, B3, "`M1 - B3 = +147.61 bps/d`", 147.61),
            (M3, M1, "`M3 - M1 = +20.42`", 20.42),
            (M4, M3, "`M4 - M3 = +46.39`", 46.39),
            (M4, B3, "**`M4 - B3 = +214.43 bps/d`**", 214.43),
        ):
            later, ci = self.difference(a, b)
            self.add(
                f"{a[:2]} loses less than {b[:2]} from the back of the queue", quote, published, later, ci,
                "corrected engine on the same 32 days, then on the 32 holdout days; both strategies lose money", engine=back,
            )
        self.add(
            "M1 loses less than B3 and B1 on Tardis L2", "`M1` cuts Tardis L2 bleed **8.3×** vs `B3`", 8.3, [], None,
            "withdrawn by PR 16, not rerun with the corrected engine", engine=back,
        )
        for symbol, quote, published in (
            ("BTCUSDT", "**`+0.2009`** on `BTCUSDT`", 0.2009),
            ("ETHUSDT", "**`+0.1939`** on `ETHUSDT`", 0.1939),
            ("SOLUSDT", "**`+0.1541`** on `SOLUSDT`", 0.1541),
        ):
            days = self.replays.days
            ic = days[(days.symbol == symbol) & (days.split == "holdout")].sort_values("date").alpha_ic_5s
            t = newey_west_t(ic)[0]
            self.add(
                f"The alpha predicts the 5 s return on {symbol} (information coefficient)", quote, published,
                [ic.mean()], interval(ic.mean(), t, ic.size), "frozen model on the 32 holdout days, computed here",
            )

    def synthetic(self) -> None:
        settings = committed_json(CORRECTED, "results/exploration_map.json")["cells"]
        worse = sum(c["gain_vs_noinfo"]["belief_ucb"] < 0 for c in settings)
        slow = [c["gain_vs_noinfo"] for c in settings if c["flow"] == "symmetric" and c["kappa"] == 0.002 and c["theta"] > 0.2]
        self.add(
            "belief_ucb keeps most of the gain of active exploration", "Captures **79.3%–92.6%** of active DP's gain",
            79.3, [100 * min(g["belief_ucb"] / g["active"] for g in slow)], None,
            f"exact values: worse than no exploration in {worse} of {len(settings)} settings, so the claim holds only for "
            "slow symmetric flow", verdict="weaker",
        )
        self.add(
            "uniform_kappa beats the frozen pilot under fixed_duration stress",
            "**`+2.95` / `+3.95`** (beats `independent` `8.26` / `8.14`)", 2.95, [], None,
            "no independent rerun; the later README adds that it costs about 0.3 when the model is right",
        )
        for name, quote in (
            ("kappa_theta75_k10_T30", "| **+0.05857** | **40.1%** |"),
            ("kappa_theta75_k25_T60", "| **+0.06379** | **32.7%** |"),
            ("bt_uncertain_theta_T30", "| **+0.03208** | **31.6%** |"),
        ):
            r = self.simulated[name]
            self.add(
                f"Bayes-adaptive control beats Q-MDP in {name}", quote, r["dp_gain"], [r["simulated_gain"]],
                r["simulated_ci95"], "independent simulation committed with PR 16",
            )
        for name, quote, value in (
            ("baseline_T30", "| 30 | +0.00384 | 8.6%", 0.00384),
            ("kappa_theta15_T30", "| 30 | +0.00009 | 2.5%", 0.00009),
        ):
            self.add(f"Bayes-adaptive control beats Q-MDP in {name}", quote, value, [], None, "not among the simulated cases")

    def second_publication(self) -> None:
        engine = "corrected engine"
        value, ci = self.mean(M5, "optimistic")
        self.add(
            "M5 earns from the front of the queue", "**`M5_FillEdge`** | -3.93 | +166.73", 166.73, [value], ci,
            "32 holdout days, run once with everything frozen. The study days were no longer unused when M5 was designed",
            commit=CORRECTED, engine=engine,
        )
        for a, b, quote, published in (
            ("M2_ExecFeedbackHMM_CJ", M1, "`M2 - M1` is `+20.60 bps/day`", 20.60),
            (M4, B3, "most of the improvement from `B3` to `M4` (`+226.55 bps/day`)", 226.55),
        ):
            later, ci = self.difference(a, b)
            self.add(
                f"{a[:2]} loses less than {b[:2]} from the back of the queue", quote, published, later[1:], ci,
                "32 holdout days, run once with everything frozen", commit=CORRECTED, engine=engine,
            )


def census(replays: Replays) -> Json:
    c = Census(replays)
    c.market()
    c.synthetic()
    c.second_publication()
    counts = pd.DataFrame(c.rows).groupby(["commit", "status"]).size()
    return {
        "rows": c.rows,
        "counts": {commit: counts[commit].to_dict() for commit in counts.index.unique("commit")},
        "left_out": [
            "speed, memory and variance-reduction figures (engineering claims)",
            "the switching-regime lower bound, corrected from 13.0%-68.3% to 11.5%-59.7% in c891d6d (a bound, not a gain)",
            "the flow symmetry ablation (no method is said to win)",
        ],
    }
