# queue_fill: choices fixed before any replay was run (2026-12-25)

Written after reading the two commits and their committed results, before running either engine on market data.

1. **Days for the fill-by-fill measurement (question 1) and the size response (question 2).** First OOS day of the
   study, 2023-08-16, on BTCUSDT (most liquid) and SOLUSDT (least liquid). If the replays are cheap enough, the same
   tables are also given on all 96 OOS asset-days, next to the chosen days and never instead of them.
2. **The trade that caused a fill.** The first print, in tape order, of the fill's millisecond that has the opposite
   aggressor side and a price at or through the order's price. This is what the old engine tests. Two more lenient
   denominators are also given: all such prints in the same millisecond, and all such prints until the end of the
   one-second step.
3. **Sizes.** Order notional 100, 1,000, 10,000 and 100,000 USD, with the inventory limit kept at 10 clips. One extra
   point at 0.01 USD stands for the limit of a clip that no print can fail to fill.
4. **Strategies.** M3, M4 and M1 as the losing strategy.
5. **Decomposition.** The corrected engine gets two switches, one for the volume cap and one for the quote-crossing
   rule. Both off has to reproduce the committed old results, both on the committed new ones, on all 32 OOS days.
6. **New data for the buggy engine (question 5).** All 32 holdout days of the repository's `holdout_dates()`, so there
   is nothing to pick. If downloads prevent it: the first, then every fourth of them.
7. **Rival for C6.** `B0_StaticTouch`, which always quotes both sides at the touch and uses no signal. It is the first
   and simplest entry of the repository's ladder. Exposure is the mean absolute inventory in clips, averaged over the
   sample. Scaling to equal turnover is exploratory.
8. **Trials for C3.** The number of cells the README itself states for its frontier: 192 for M3 and M4 (9bf335c), 240
   for M5 (c413237). The count of strategies times queue bounds is exploratory.
9. **C7.** The costs charged are the maker fee (0 bps) and the closing liquidation (half the spread plus 2.5 bps on the
   terminal position). Both are doubled. The spread a passive order earns is income, not a cost.
10. **M5.** Only committed results are read. No replay of M5 is run, so C1 is `n/a` for it.
