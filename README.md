# Portfolio Management & Optimization (Markowitz Model)

A Python implementation of Modern Portfolio Theory. The script computes asset statistics, finds the minimum-variance and maximum-Sharpe portfolios, plots the efficient frontier, and runs a Monte Carlo simulation of random portfolios.

![Efficient Frontier](frontiere_efficiente.png)

## Features

- Annualized returns, volatilities, covariance and correlation matrices
- **Minimum-variance portfolio**
- **Maximum Sharpe ratio portfolio** (tangency portfolio)
- **Efficient frontier** computed by constrained optimization
- **Monte Carlo simulation** (20,000 random portfolios)
- Long-only constraint (no short selling): weights sum to 1 and each weight is between 0 and 1
- Plots: efficient frontier, portfolio allocations, price history

## Method

For a weight vector `w`, expected returns `mu` and covariance matrix `S` (annualized with 252 trading days):

| Quantity | Formula |
|---|---|
| Portfolio return | `w^T mu` |
| Portfolio volatility | `sqrt(w^T S w)` |
| Sharpe ratio | `(R_p - R_f) / sigma_p` (with `R_f = 3%`) |

Optimizations are solved with `scipy.optimize.minimize` (SLSQP). The efficient frontier is obtained by minimizing volatility for a range of target returns.

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas scipy matplotlib
```

## Usage

Run with built-in simulated data (fixed random seed, reproducible):

```bash
python portefeuille.py
```

Run with your own price data:

```bash
python portefeuille.py prices.csv
```

The CSV must have dates in the first column and one column of prices per asset:

```
Date,AAPL,MSFT,GLD
2022-01-03,182.01,334.75,168.20
2022-01-04,179.70,329.01,167.90
...
```

## Example results

Results on 5 simulated assets (Equities A, Equities B, Tech, Bonds, Gold):

| Portfolio | Return | Volatility | Sharpe |
|---|---|---|---|
| Equal-weighted | 18.96% | 11.30% | 1.413 |
| Minimum variance | 9.24% | 5.57% | 1.121 |
| Maximum Sharpe | 15.07% | 7.63% | 1.583 |

The optimized maximum-Sharpe portfolio delivers a better risk-adjusted return than the naive equal-weighted one.

![Allocation](allocation.png)

## Project structure

```
.
├── portefeuille.py            # main script
├── frontiere_efficiente.png   # efficient frontier plot
├── allocation.png             # portfolio allocations
├── prix.png                   # price history
└── README.md
```

## Limitations

- The default dataset is **simulated** for educational purposes.
- Expected returns and covariances are estimated from historical data, so the optimal weights are sensitive to the estimation period.
- No transaction costs, taxes or rebalancing are modeled.

## Possible improvements

- Backtesting with periodic rebalancing
- Value at Risk (VaR) and Conditional VaR
- Maximum weight per asset
- Download real market data with `yfinance`

## Disclaimer

This project is for educational purposes only and is **not investment advice**.

## License

MIT
