"""One-way trading costs of large NYSE stocks by year, rebuilt from numbers printed in the text of Jones (2002).

Charles M. Jones, "A Century of Stock Market Liquidity and Trading Costs", Columbia University, 22 May 2002.
Total one-way cost = half the quoted spread of Dow Jones stocks + average NYSE commission (section 2.3, Figure 4).
The annual series exists only as a plot, which was not read. The anchors are values stated in the text of section 2
(page numbers come from a text extraction and may be off by one):

- the total was at least 1.00% in every year from 1953 to 1975 and below 0.50% from 1991 on (p. 9);
- commissions were about 0.90% in 1974 and halve every seven or eight years from 1976 on (p. 9-10);
- Dow spreads were about 0.60% in the 1950s and in the 1980s (p. 5-6), 0.224% just before May 1997 (p. 24)
  and 0.181% in 2000 (p. 23).

Checks against numbers that are not used as anchors: the text puts commissions at 0.24% for 1991-1993 and 0.13% for
1997 (p. 8); `commission` gives 0.19% for 1992 and 0.12% for 1997, so the schedule is a little too kind.

A second source, for comparison: Kenneth R. French, "Presidential Address: The Cost of Active Investing", Journal of
Finance 63 (2008), Table V, p. 1553. Revenue of securities firms from trading US equity per dollar of volume, in basis
points: 146 in 1980, 82 in 1985, 64 in 1990, 51 in 1995. Buyer and seller both pay it, so one side pays about half.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FIRST, LAST = 1974, 2000  # 1974, the warm-up year in which the first book is opened, is charged like 1975
COMMISSION_1974 = 0.0090
HALVING_YEARS = 7.5
SPREAD_YEARS = (1975, 1989, 1997, 2000)
SPREADS = (0.0060, 0.0060, 0.00224, 0.00181)
TOTAL_YEARS = (1975, 1991, 2000)
TOTALS = (0.0100, 0.0050, 0.0019)
FRENCH_YEARS = (1980, 1985, 1990, 1995)
FRENCH_BPS = (146, 82, 64, 51)


def commission(years: NDArray[np.int_]) -> NDArray[np.float64]:
    return COMMISSION_1974 * 0.5 ** (np.maximum(years - 1975, 0) / HALVING_YEARS)


def one_way_cost(years: NDArray[np.int_], totals_only: bool = False) -> NDArray[np.float64]:
    """Cost as a fraction of the traded value, nan outside 1974-2000.

    `totals_only` uses the two statements about the total (1.00% in 1975, 0.50% in 1991) joined by a line in logs.
    """
    if totals_only:
        cost = np.exp(np.interp(years, TOTAL_YEARS, np.log(TOTALS)))
    else:
        cost = commission(years) + np.exp(np.interp(years, SPREAD_YEARS, np.log(SPREADS))) / 2
    return np.where((years >= FIRST) & (years <= LAST), cost, np.nan)


def french_one_side(years: NDArray[np.int_]) -> NDArray[np.float64]:
    """Half of French's cost per dollar traded, log-interpolated and held at its 1980 value before 1980."""
    return np.exp(np.interp(years, FRENCH_YEARS, np.log(FRENCH_BPS))) * 1e-4 / 2
