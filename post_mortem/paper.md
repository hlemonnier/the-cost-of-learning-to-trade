# Unused data do not test the simulator: what would have caught four failed backtests

*Hugo Lemonnier, 25 December 2026. [Code and results](https://github.com/hlemonnier/the-cost-of-learning-to-trade/tree/main/post_mortem).*

A simulator bug gave one of my market-making strategies a gain of 315 bps a day, on the assumption that its orders are first in the queue. That result also passes a deflated Sharpe ratio computed for 192 trials, the size of the grid in that study. On 32 days outside the study, the same simulator confirmed it: +125 bps a day, with a t statistic of 4.0. With the fill rules corrected, those days give −6.

This is one of four gains that I published on 8 December 2026 and that did not last. Other days or later years exposed the other three. They could not expose this one, because they go through the same simulator. A rerun with a smaller order would have: the published engine returns the same bps from $0.01 to $100,000.

This paper takes the four cases apart, then runs eight ordinary checks on them and on three later results that held. No check separates the two groups reliably, and an honest strategy often fails some of them too.

## Four gains that did not last

| Gain | As published on 8 December 2026 | Later evidence | What went wrong |
|---|---|---|---|
| M4, market making with a price forecast | +314.6 bps a day over 32 days if first in the queue, −128.0 if last | −23.3 if first in the queue, same days | A trade of any size filled a whole $10,000 order |
| Study F, short-lived price dislocations | +125.1 bps on 6 days, t = 2.75 | −2,774 bps on 292 other days, t = −1.16 | A test on six days of a strategy with rare, large losses |
| v2, bitcoin futures in USDC against USDT | +12.3 bps in 12 months | −290.0 over the next 21 months | No margin over costs, and most of the expected funding never came |
| Policy on 49 US industries | Sharpe ratio 0.99 over 1975 to 2025 | 0.15 since 1996, t = 0.8 | An average over 51 years hid the end of the gain |

One basis point (bps) is 0.01%. All figures are net of the costs that each repository assumes. The first and third results were reproduced to the printed digit with the code as it stood before the corrections. The other two are quoted from their first commit. I test their later restatements, which differ little: +125.9 bps with corrected code, reproduced from the raw archives, and a Sharpe ratio of 1.03 on revised data. The t statistics of Study F, here and in its own section, use hourly results, as its README does. The eight checks use daily results for every claim.

A fifth repository shows the alternative. In Market_Making_Strat, [a research note](https://github.com/hlemonnier/Market_Making_Strat/blob/a07745c/docs/research/archive_backtest_2026-12.md) gives the development gain of +34 USD, labelled "not evidence of an edge". The README reports only the loss on held-out hours.

## The bug that unused data confirmed

An order first in the queue should fill only as much as trades. In my simulator, any trade at its price filled all of it, so a trade of $1.55 filled $10,000. In the published run, 90% of M4's fills were larger than the trade that caused them, and 79% of the dollars went beyond the size of that trade.

The bug does more than multiply volume. Small trades carry little information, so filling them is good business. M4's fills no larger than their trade lose 0.15 bps over the next five seconds. Those 100 to 300 times larger, the best group, gain 0.33. The simulator turned each small trade into a $10,000 fill, and many such fills made a steady profit.

![M4 by order size: the published engine gives +315 bps a day at every size, and the corrected one falls from +314 at $0.01 to −107 at $100,000](figures/size.svg)

The published figure is what the corrected engine gives for an order of almost nothing. This does not make M4 a strategy for small orders. The curve assumes first place in the queue, which these data cannot verify, and the same README row gave −128 bps a day for last place.

The tests could not show the error. They compared the C++ engine with the Python one, and both followed the same rule. Two tests even contain it: in one, a trade of 2 coins fills 99.95, but the test counts fills and not coins. Totals can hide it as well. On BTCUSDT on 16 August 2023, M4's fills add up to 1.01 times the trades behind them, although 87% of the fills are too large. On SOLUSDT the same day the ratio is 3.21. The comparison has to be made fill by fill.

## Six days

Study F passed its test on six days: a gain on each day, and 12 of 16 combinations of execution and fee significant after a [false discovery correction](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). The README said that the strategy "overcomes the taker fee wall".

To see what such a test is worth, I set the edge to zero. The strategy loses on the unused days, so I subtracted its average result from every hour. I then ran the study's one-sided 5% test on pairs of three-day windows. The main combination passes 23% of the time, with an interval of 14% to 33%. Twelve or more of the 16 combinations survive the correction 16% of the time.

![Share of samples with no edge that pass the test of Study F, by number of days](figures/days.svg)

More days alone do not repair it: at 384 days the test still passes 14% of the time. The strategy earns a little on most days and loses a lot on a few: 10 June 2023 cost 2,174 bps. A sample without such a day looks better than it should, and its t statistic cannot know.

Luck of this kind is not the whole story. Only 0.4% of the pairs of unused windows, taken as they were, reach the restated t of 2.88. On the published days the strategy's own results were also unusually even: only 4% of the pairs have a smaller daily spread. And the result came after 60 counted trials. The research report printed the resulting deflated Sharpe ratio, 0.58, where 0.95 is the usual bar. The README did not.

## An average over 51 years

![Net Sharpe ratio of the industry policy by period](figures/decades.svg)

The industry policy made 96% of its growth before 1996. The t statistic of the full sample is 5.6, and it falls below 1.96 for every sample that starts in 1991 or later. The README printed the answer in the same bullet as the headline: −0.08 on the locked years 2016 to 2025.

Older data would have misled me too. From July 1927 to 1974, years that the repository never scored, the policy has a Sharpe ratio of 0.94 and a t statistic of 6.0 on the 36 industries with data. More than 47 earlier years confirm a gain that later died.

The early gain was probably not tradable either. It breaks even at a one-way cost of 30 bps. From the text of [Jones (2002)](https://business.columbia.edu/sites/default/files-efs/pubfiles/4048/A%20century%20of%20Market%20Liquidity%20and%20Trading%20Costs.pdf) I estimate the cost for large US stocks at roughly 120 bps in 1975 and 29 in 1995. At those costs, the published trades of 1975 to 1995 fall from a Sharpe ratio of 1.67 to −3.08. The policy takes costs into account, so it would not have traded at all.

## A rule with no margin

The rule v2 trades the gap between bitcoin futures quoted in USDC and in USDT when the gain it expects exceeds the costs. In the 12 published months it earned 0.27 bps per trade after 6.17 bps of costs, with a t statistic of 0.4. A nine-month walk-forward looked better, at +63.1 bps against +34.2 for a fixed threshold. Over the next 21 months the two versions lost 290 and 46 bps, and the fixed threshold earned 22.

The largest fault of the rule is its funding forecast. It expected 3.1 bps of funding per trade and received 0.4. Without that term it would have lost 114 bps instead of 290. The forecast was just as wrong in the 12 published months, though. What changed is the stablecoin part of the gap: 43% of it closed within 72 hours in those months, and 15% later. The code also had two bugs, and with both corrected the 12 published months give −2.9 bps.

The data that refute v2 were public before it was. Its sample ends in February 2025, and the README came 21 months later. That README printed a deflated Sharpe ratio of 0.29 and called nine months "not sufficient to claim standalone alpha". It also claimed a significantly lower tail risk. Over those nine months v2 held an average position of 0.17 against 0.30 for the fixed threshold, and at equal exposure the advantage disappears.

## Eight checks on the same claims

I wrote down eight checks and their thresholds before computing any of them. I already knew the failures, and the volume check is the correction of a known bug turned into a test.

| Check | Raises a flag when |
|---|---|
| C1 Volume | A simulated passive fill is larger than the volume traded at or through its price |
| C2 Significance | One-sided p above 5%, from the [Newey-West](https://ideas.repec.org/a/ecm/emetrp/v55y1987i3p703-08.html) t statistic of daily results |
| C3 Deflated Sharpe | Below 0.95 with the trial count that the repository states, or the size of its published grid ([Bailey and López de Prado 2014](https://doi.org/10.2139/ssrn.2460551)) |
| C4 Concentration | The best of ten equal blocks holds more than half of the gain |
| C5 Decay | The later half has less than half the Sharpe ratio of the earlier half |
| C6 Simplest rival | The 95% interval of the difference with the repository's simplest rule, at equal average exposure, includes zero |
| C7 Costs | The rerun with doubled costs does not earn |
| C8 New data | The nearest unused stretch of the same length has the opposite sign |

The four gains make six claims, because M3 is a second strategy with the same bug and v2 has two versions, of which the walk-forward is tested as restated, at +61.3 bps. The three results that held come from the same repositories. Each was fixed first and earned on later data: M5, which quotes only when it expects the fill itself to pay; a rule that buys SOL after a sharp fall; and a simpler rule on the same USDC-USDT gap, for four coins. The last was the secondary target of a test whose main target, bitcoin alone, was missed. "Held" does not mean proven. M5 also assumes first place in the queue, and the other two owe much of their later gain to a few days or weeks. Studies finished after these checks weaken two of them. In Market_Making_Strat, [the idea behind M5](https://github.com/hlemonnier/Market_Making_Strat/blob/52f5819/docs/research/fill_edge_2026-12.md) is not reliably profitable on bitcoin or ether from the back of the queue, at any fee tested. The SOL rule earned only 6.7 bps per trade, with a t statistic of 1.1, on the ten most traded spot pairs of 2017 to 2020. SOL also had the third best rebound of 275 coins, so [its repository](https://github.com/hlemonnier/microstructure-alpha-lab/blob/b08c858/docs/research_report.md#94-fading-and-what-to-expect-from-sol) now gives 26 bps per trade as a better guess than the 65.5 of the later data.

Two checks needed a choice. The simplest rival of the SOL rule is holding SOL at the same average exposure, a rule that I added. The unused data of the queue strategies are 32 days spread over the following six months, and those of the SOL rule are shorter than its sample.

Three more claims have an unclear outcome, so they are in the figure and in no count. The simpler rule on bitcoin alone earned later but less than the fixed threshold, which it had to beat, and the fixed threshold never had a target. The claim on US stocks was a ranking against another policy, which these checks do not test.

![The eight checks on each claim, with the t statistic on unused data](figures/matrix.svg)

**New data.** Tested at 5%, unused data confirm the two claims made by the bug and none of the other four that failed. They also confirm the three that held. Part of this is circular, because the labels come from the same data. The two false confirmations are not. For the industries, the unused data are the locked years 2016 to 2025; the years before 1975 would have confirmed them. My frozen check looked only at the sign, and for the walk-forward at a shorter stretch. It caught 2 of 6.

**Volume.** C1 flags every claim with passive fills, so the flag alone decides nothing. Study F and the corrected queue simulator fill a whole order once the price moves through it. That explains 44 of Study F's 73 passive exits and 7,700 of M5's 3,938,316 fills. With every fill capped at the traded volume, M5 earns 169 bps a day instead of 167, while M4 goes from +315 to −5. What counts is whether the result moves. I did not repeat this for Study F.

**Concentration and decay.** These mostly repeat a low t statistic. A steady strategy with v2's t would raise them 100% and 85% of the time. Two claims are exceptions. A steady strategy with the industries' t would raise them 0% and 3% of the time, and one with the SOL rule's t would raise the decay flag 5% of the time. The industries failed and the SOL rule held, so even a surprising flag does not decide. Still, on the industries two checks that cost nothing saw what a deflated Sharpe ratio of 1.00 did not.

**Simplest rival.** C6 flags 4 of 6 failures and none of the results that held. This may be chance: if the labels of the nine claims are shuffled, the best of the eight checks does as well 19% of the time. Two of the flags are also fragile. The one on the walk-forward vanishes with longer bootstrap blocks, and the one on the industries vanishes against the repository's older policy. C6 misses the bug because the rival, which always quotes, loses heavily with either engine: 855 bps a day with the published one and 1,498 with the corrected one.

**Costs.** C7 flags no failure. The rule v2 trades less when costs double, and the queue study assumes a fee of zero. With the same trades at doubled costs, both versions of v2 would have been flagged.

Nor is a flag proof of anything. I simulated steady strategies with normal daily returns and a true edge, after 20 trials:

| True Sharpe ratio | Years of data | At least one flag among C2 to C5 | C3 alone |
|---|---|---|---|
| 1.0 | 5 | 90% | 90% |
| 1.5 | 3 | 85% | 84% |
| 2.0 | 3 | 57% | 53% |
| 2.0 | 5 | 24% | 19% |

## The rest of the READMEs

The four gains were picked because they failed. For a denominator, I listed the main statements in the four READMEs, before their corrections, that a strategy or method earns, improves or beats something, leaving out speed. The list also covers what was added with the corrected queue simulator and the four-coin rule. Of 68 statements, 24 say that a strategy earns after costs on market data. Later evidence contradicts 14, weakens 7, supports 1 and does not exist for 2. M5 counts as weakened here: its later gain of 102 bps a day is clearly below the published 167. Many of these statements share a cause, and each was rated once, with no second reader. The SOL rule was published later and is not among them.

## Related work

Others have dissected their own systems. [Yan (2026)](https://charlieyan.com/papers/dollar-correct-time-wrong.pdf) lists twelve classes of bugs from one options program with a check for each. [Vidovich and Zerjal (2026)](https://arxiv.org/pdf/2610.21846) trace ten checks to six defects of one live system. [Zhang (2026)](https://arxiv.org/html/2611.06607v1) reviews more than two dozen research campaigns and the failures that the author's own gates missed.

That statistical corrections cannot see simulator faults is known. [Bailey et al. (2017)](https://doi.org/10.21314/JCF.2016.322) write that their procedure "does nothing to evaluate the correctness of a backtest". [Gençay (2026)](https://arxiv.org/html/2608.27734) planted a look-ahead, and both the deflated Sharpe ratio and the holdout approved it. I add a measured case from published work, where the fault is the quantity filled.

The faulty rule is not only mine. It is the documented default of [hftbacktest](https://hftbacktest.readthedocs.io/en/latest/order_fill.html), whose manual asks for orders small enough to have no impact. [NautilusTrader](https://nautilustrader.io/docs/latest/concepts/backtesting/trade-execution/) caps each fill at the size of the trade.

Two results on other people's strategies agree with these cases. [Gelman and Carlin (2014)](https://doi.org/10.1177/1745691614551642) explain why a significant result from a small sample is usually too large. [Falck, Rej and Thesmar (2022)](https://doi.org/10.1080/14697688.2022.2098810) find that dependence on a few observations predicts decay, while a weak t statistic does not.

## Limits

- The checks were chosen after the failures were known. The claims, their labels and the extra tests came after the first results, and some answer a review of the first draft. After that review, three claims first labelled failed, failed and held became unclear. A fair test would fix all of them before the next publication.
- Nine claims from one author, several of them on the same data, cannot give error rates.
- The label of the industries rests on a split of the sample that contains the claim, which is close to what C5 does.
- The pass rates of Study F reuse one history of 96 three-day windows, dominated by one crash.
- The audits, the reruns, the ratings of the READMEs, the reviews and the first draft of this text were done by Claude, an AI model by Anthropic.

## What I would run before the next publication

1. Rerun the backtest at a tenth of the order size. If the bps do not move, the simulator does not see volume.
2. Print the result by sub-period, and against the simplest rule at equal exposure, before the total.
3. Remove the edge from the data and count how often the test still passes. If it is far above 5%, change the test before adding days.
4. Search for data published since the sample ended.
5. Put the number that contradicts the headline in the same sentence.

## Reproducing this paper

Scripts rebuild the results from public data and from the repositories' commits, and fill them into this text. They are in the [post_mortem folder](https://github.com/hlemonnier/the-cost-of-learning-to-trade/tree/main/post_mortem) of the-cost-of-learning-to-trade. A few details, the definitions, the dates and other authors' numbers are typed. So are the numbers of the studies that came after these checks.

The commits read are:

- the-cost-of-learning-to-trade: [`49041b9`](https://github.com/hlemonnier/the-cost-of-learning-to-trade/commit/49041b9), [`9bf335c`](https://github.com/hlemonnier/the-cost-of-learning-to-trade/commit/9bf335c) and [`c413237`](https://github.com/hlemonnier/the-cost-of-learning-to-trade/commit/c413237)
- microstructure-alpha-lab: [`251bf58`](https://github.com/hlemonnier/microstructure-alpha-lab/commit/251bf58) and [`38d4672`](https://github.com/hlemonnier/microstructure-alpha-lab/commit/38d4672)
- Crypto-Premium-Regime-Gating: [`d38ed6a`](https://github.com/hlemonnier/Crypto-Premium-Regime-Gating/commit/d38ed6a), [`6ba4bd2`](https://github.com/hlemonnier/Crypto-Premium-Regime-Gating/commit/6ba4bd2) and [`1c4ee0b`](https://github.com/hlemonnier/Crypto-Premium-Regime-Gating/commit/1c4ee0b)
- premia-lab: [`15e321a`](https://github.com/hlemonnier/premia-lab/commit/15e321a), [`aa2c2b0`](https://github.com/hlemonnier/premia-lab/commit/aa2c2b0) and [`c70945b`](https://github.com/hlemonnier/premia-lab/commit/c70945b)
- Market_Making_Strat: [`a07745c`](https://github.com/hlemonnier/Market_Making_Strat/commit/a07745c)

## References

- David H. Bailey, Jonathan M. Borwein, Marcos López de Prado, Qiji Jim Zhu (2017). [The Probability of Backtest Overfitting](https://doi.org/10.21314/JCF.2016.322). Journal of Computational Finance, 20(4), 39-69.
- David H. Bailey, Marcos López de Prado (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551). Journal of Portfolio Management, 40(5), 94-107.
- Yoav Benjamini, Yosef Hochberg (1995). [Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). Journal of the Royal Statistical Society, Series B, 57(1), 289-300.
- Antoine Falck, Adam Rej, David Thesmar (2022). [When Do Systematic Strategies Decay?](https://doi.org/10.1080/14697688.2022.2098810). Quantitative Finance, 22(11), 1955-1969.
- Andrew Gelman, John Carlin (2014). [Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors](https://doi.org/10.1177/1745691614551642). Perspectives on Psychological Science, 9(6), 641-651.
- Eray Gençay (2026). [What Survives Honest Evaluation? Leakage-Safe, Search-Aware Assessment of LLM-Driven Trading Strategy Discovery](https://arxiv.org/html/2608.27734). arXiv preprint 2608.27734.
- hftbacktest project (2026). [Order Fill (documentation)](https://hftbacktest.readthedocs.io/en/latest/order_fill.html). hftbacktest documentation, latest.
- Charles M. Jones (2002). [A Century of Stock Market Liquidity and Trading Costs](https://business.columbia.edu/sites/default/files-efs/pubfiles/4048/A%20century%20of%20Market%20Liquidity%20and%20Trading%20Costs.pdf). Working paper, Columbia Business School, version of 22 May 2002.
- NautilusTrader project (2026). [Trade Execution (backtesting documentation)](https://nautilustrader.io/docs/latest/concepts/backtesting/trade-execution/). NautilusTrader documentation, latest.
- Whitney K. Newey, Kenneth D. West (1987). [A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix](https://ideas.repec.org/a/ecm/emetrp/v55y1987i3p703-08.html). Econometrica, 55(3), 703-708.
- Alex Vidovich, Zivana Zerjal (2026). [Where Backtests and Live Trading Part Ways: Six Defects from One Intraday System](https://arxiv.org/pdf/2610.21846). arXiv preprint 2610.21846 (also SSRN 7517378).
- Charlie Yan (2026). [Dollar-Correct, Time-Wrong: Twelve Backtest Bugs That Survive Reconciliation](https://charlieyan.com/papers/dollar-correct-time-wrong.pdf). Author's website, draft v0.3, August 2026.
- Henry Zhang (2026). [Hard to Fool: A Bounded LLM Research Loop for Quantitative Finance, and What Two Dozen Campaigns Found](https://arxiv.org/html/2611.06607v1). arXiv preprint 2611.06607.

Every quoted passage was read in the source. The three method papers behind C2, C3 and the false discovery correction are cited from their abstract or record.
