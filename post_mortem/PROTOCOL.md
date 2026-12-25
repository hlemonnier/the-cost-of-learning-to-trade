# Test battery, fixed before it was run on any case

Written 2026-12-25, before the checks below were computed on any of the cases. The failures themselves were
already known, so the battery is chosen in hindsight. That is a limit of the study, and the paper says so.

## What a case is

A claim is one published number: a strategy, a sample and a cost assumption, as printed in the repository's
README at a given commit. The series tested is the net profit and loss per calendar day over the claim's own
sample. The battery may use only what existed on the day the claim was published.

Each claim has a truth label that comes from later evidence, never from the battery:

- `failed`: a correction or an unused sample reverses the claim.
- `held`: a test with a rule written in advance, run once on unused data, supports the claim.

## Checks

| Id | Check | Raises a flag when |
|---|---|---|
| C1 | Volume conservation: simulated passive fills against the trades that caused them | a fill is larger than the volume traded at or through its price |
| C2 | Daily t: Newey-West t of daily net PnL, Student with n - 1 degrees of freedom | one-sided p > 0.05 |
| C3 | Deflated Sharpe ratio with the trial count that the repository itself states | DSR < 0.95 |
| C4 | Concentration: the sample is cut into 10 equal consecutive blocks (into days if it has fewer than 10) | the best block holds more than half of the total |
| C5 | Decay: Sharpe ratio of the later half over that of the earlier half | ratio < 0.5 |
| C6 | Simplest rival: paired difference with the simplest rule in the repository, scaled to the same average exposure | the 95% interval of the difference includes zero |
| C7 | Cost stress: every fee and spread doubled | net result <= 0 |
| C8 | Next data: the same frozen rule on the nearest unused stretch of the same length | the net result changes sign |

A check that cannot be applied to a claim is `n/a`, with the reason. C8 needs data the author had not used, so it
is reported apart from the seven that need none.

Thresholds are the usual ones (5%, 95%, one half, doubling). None was tuned. No check is dropped or added after
the results are seen; anything else that is computed is labelled as exploratory.

## Cost of a check

- Processor time of the check itself, measured on this machine, given the claim's daily series.
- New data needed, in calendar days.
- Whether the repository had already printed the number.
