"""Every headline claim of the README at commit aa2c2b0 that says a method earns, improves or beats something.

Scope: the section "Headline Findings", all bullets except the last one (solver reliability). A sentence with several
independent claims gives several rows. The evidence is filled in from the report, so no number is typed here.

Status:
    held      supported by a frozen rule on data or seeds that the repository had not used
    weaker    same direction, but at most half as large, or not distinguishable from zero, in the later evidence
    failed    the later evidence reverses the claim, or shows nothing where the claim says that the policy earns
    untested  no evidence later than the claim was found or could be made here
"""

from __future__ import annotations

from typing import Any

Json = dict[str, Any]


def census(report: Json) -> list[Json]:
    period = report["policies_by_period"]
    v2 = period["premia_v2_full 1x"]
    versus = report["v2_minus_rivals_sharpe"]
    ratios, fresh, unused, us = (report[k] for k in ("ratios", "fresh_synthetic_seeds", "unused_data", "us_equities"))
    capacity, seeds, record = ratios["capacity_peak_pnl"], fresh["crisis_high_cost"], report["published_oos"]
    null, legacy_us, v2_us = fresh["pure_null"]["fee_reduction"], *(
        [us["rerun_on_todays_yahoo_data"][f"{p} {m}x"]["all"] for m in (1, 2, 3)] for p in ("legacy_n0", "premia_v2_full"))

    def interval(row: Json) -> str:
        return f"{row['diff']:+.2f} [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"

    def rows_2026(panel: str, policy: str, multiples: tuple[int, ...]) -> str:
        return " / ".join(f"{unused[panel][f'{policy} {m}x']['net_sharpe']:+.2f}" for m in multiples)

    recent = v2["1996-2025"]
    claims = [
        ("Full-sample Net Sharpe `+1.028` (Lo t = +5.56, Deflated SR = 1.000, FF5+Mom alpha = +1.29%/yr, NW t = +5.08)",
         "failed", f"1996-2025: Sharpe {recent['net_sharpe']:+.2f}, t {recent['lo_t']:.2f}; Locked OOS "
         f"{v2['2016-2025']['net_sharpe']:+.2f}, t {v2['2016-2025']['lo_t']:.2f}, printed in the same bullet. It did "
         "earn in the archive of 1975-1995, before the costs of the time."),
        ("Beats legacy v1 `legacy_n0` (`+0.349` SR) by `+0.679` (95% CI [+0.342, +1.044], p < 0.001)",
         "weaker", f"1996-2025: Sharpe difference {interval(versus['legacy_n0 1996-2025'])}; "
         f"2016-2025: {interval(versus['legacy_n0 2016-2025'])}."),
        ("Empirical Bayes + GP attenuation causally cut gross leverage to `0.15x` and fee burn to `3.2 bps/yr` (near-zero "
         "`+0.057` SR, `-1.11%` MaxDD vs `legacy_n0`'s `-0.383` SR / `-5.89%` MaxDD)",
         "weaker", "Drawdown per unit of gross exposure, Locked OOS: "
         "{:.1f}% for v2 against {:.1f}% for legacy_n0.".format(*reversed(
             ratios["kf49_oos_drawdown_pct"]["per_unit_of_exposure"]))),
        ("and earned `+0.433 / +0.427` under 2x/3x fee stress",
         "weaker", f"t {record['2x_t']:.2f} on ten years at 2x; a higher cost should not raise the Sharpe ratio from "
         f"{v2['2016-2025']['net_sharpe']:+.2f}, so the cell is noise. January to October 2026 at 1x/2x/3x: "
         f"{rows_2026('kf49_2026', 'premia_v2_full', (1, 2, 3))}, with a standard error of about "
         f"{unused['kf49_2026']['premia_v2_full 2x']['net_sharpe_se_lo']:.1f}. PR 7 removed the sentence."),
        ("Monotonic Locked OOS (`2022-2025`) ablation progression from `baseline_ols` (`-0.297`) -> `v2_base` (`+0.340`) "
         "-> `v2_eb` (`+0.425`) -> `premia_v2_full` (`+0.523` Net SR)",
         "weaker", "The order does not repeat. KF49 Locked OOS: " + ", ".join(
             f"{x:+.2f}" for x in record["kf49_ablation_oos"]) + "; US Dev+Val: " + ", ".join(
             f"{x:+.2f}" for x in record["us_ablation_dev_val"]) + "."),
        ("`premia_v2_full` (`+0.523` Net SR) with zero beta",
         "weaker", f"t {record['us_oos_t']:.2f} on the four years. Frozen rule on unused data: 2005-2008 "
         f"{unused['us_2005_2008']['premia_v2_full 1x']['net_sharpe']:+.2f}, January to October 2026 "
         f"{unused['us_2026']['premia_v2_full 1x']['net_sharpe']:+.2f}. Same sign, never distinguishable from zero."),
        ("`12.2 bps/yr` fees (`6.5x` lower than `legacy_n0`)",
         "weaker", "{per_unit_of_exposure:.1f}x per unit of gross exposure, the rest is a book {smaller_book:.1f}x "
         "smaller.".format(**ratios["us_oos_fee"])),
        ("outright outperformance over `legacy_n0` at 2x (`+0.404` vs `+0.347`) and 3x (`+0.335` vs `+0.211`) costs",
         "failed", "2010-2025 at 1x/2x/3x: v2 {:+.2f} / {:+.2f} / {:+.2f}, legacy_n0 {:+.2f} / {:+.2f} / {:+.2f}. ".format(
             *v2_us, *legacy_us) + "Unused data at 2x/3x: 2005-2008 v2 " + rows_2026(
             "us_2005_2008", "premia_v2_full", (2, 3)) + ", legacy_n0 " + rows_2026("us_2005_2008", "legacy_n0", (2, 3))
         + "; 2026 v2 " + rows_2026("us_2026", "premia_v2_full", (2, 3)) + ", legacy_n0 " + rows_2026(
             "us_2026", "legacy_n0", (2, 3)) + "."),
        ("On `pure_null` (zero true alpha), Empirical Bayes + GP calibration cuts annual fee burn 57x (`133.0 -> 2.3 "
         "bps/yr`, MaxDD `-10.3% -> -1.5%`)",
         "weaker", "{per_unit_of_exposure:.0f}x per unit of exposure in the published seeds; ".format(
             **ratios["pure_null_fee"]) + "on ten fresh seeds {raw:.0f}x raw and {per_unit_of_exposure:.0f}x per unit. "
         .format(**null) + "The direction holds on every reading."),
        ("Under `crisis_high_cost` (3x costs + 3x vol crashes), Net Sharpe rises from `+0.694` (`legacy_n0`) to `+2.249` "
         "(`premia_v2_full`)",
         "held" if seeds["net_sharpe_gain"]["seeds_with_a_gain"] >= 9 else "weaker",
         f"Ten fresh seeds: {seeds['legacy_n0']['net_sharpe']:+.2f} to {seeds['premia_v2_full']['net_sharpe']:+.2f}, "
         f"higher in {seeds['net_sharpe_gain']['seeds_with_a_gain']} of 10. Synthetic data with a planted premium."),
        ("Almgren-Chriss impact and a `2%` ADV trade cap slashes `$1B` impact 4.4x (`134.5 -> 30.9 bps/yr`)",
         "untested", "{oos:.1f}x in the Locked OOS, against {all:.1f}x on the full sample. ".format(
             **capacity["impact_reduction_at_1000_million"]) + "The policy minimises the formula that scores it, so this "
         "says little about a market."),
        ("lifts 50%-Sharpe capacity from `$243M` to `>$1B`",
         "weaker", "In the Locked OOS the impact-naive v2 also keeps half its Sharpe ratio at $1B, so nothing is lifted. "
         "The full-sample gap comes from days on which v2 trades up to "
         f"{100 * capacity['v2_largest_trade_over_daily_volume_at_500_million']:.0f}% of a stock's daily volume at $500M."),
        ("increases peak annual net dollar P&L 5.24x over impact-naive v2 (`$9.80M/yr` vs `$1.87M/yr`)",
         "weaker", "The two peaks are at different account sizes. At $500M for both: "
         f"{capacity['full_sample_at_500_million']:.1f}x on the full sample and "
         f"{capacity['locked_oos_at_500_million']:.2f}x in the Locked OOS; at $1B in the Locked OOS "
         f"{capacity['locked_oos_at_1000_million']:.2f}x."),
        ("and 2.27x over `legacy_n0` (`$4.31M/yr`)",
         "weaker", f"{capacity['over_legacy_n0']['oos']:.1f}x in the Locked OOS, also at different account sizes."),
        ("On `$1B` Locked OOS (`2022-2025`), exact multi-period `gp_riccati` leads (`+0.460` SR, `$4.22M/yr`)",
         "untested", "Best of five policies on four years, printed without an interval."),
        ("hybrid residual PCA (`k = 5`) tightens US-equity ex-ante `vol_ratio` from `1.057 -> 1.018` and `1%` VaR "
         "exceedance from `1.57% -> 1.17%`",
         "weaker", "The volatility ratio also improves in the Locked OOS ({:.3f} to {:.3f}). ".format(
             *record["hybrid_vol_ratio_oos"]) + "The QLIKE loss improves on the full sample ({:.3f} to {:.3f}) and gets "
         "worse in the Locked OOS ({:.3f} to {:.3f}).".format(*record["hybrid_qlike_all"], *record["hybrid_qlike_oos"])),
    ]
    return [{"quote": q, "commit": report["claim"]["commit"], "status": s, "later_evidence": e} for q, s, e in claims]
