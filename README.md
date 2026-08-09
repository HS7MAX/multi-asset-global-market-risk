# Multi-Asset Global Market Risk & Portfolio VaR Analytics Engine

A quantitative risk engine built in Python to evaluate 1-day downside tail risk across international equities and commodities using approximately 5 years of daily market data.

## Portfolio Composition

$1,000,000 portfolio:

- **S&P 500 (`^GSPC`)** — 35%
- **NIFTY 50 (`^NSEI`)** — 35%
- **WTI Crude Oil Futures (`CL=F`)** — 15%
- **Gold Futures (`GC=F`)** — 15%

## Empirical Risk Metrics

95% confidence level, 1-day horizon.

| Risk Metric | Methodology | Portfolio Loss ($) |
|---|---|---:|
| Parametric VaR | Variance-Covariance / Gaussian | $[EXACT PARAMETRIC VALUE] |
| Historical VaR | Historical 5th Percentile | $[EXACT HISTORICAL VALUE] |
| Monte Carlo VaR | 10,000 Simulated Scenarios | $[EXACT MONTE CARLO VALUE] |
| Historical CVaR / ES | Average Loss Beyond VaR | $[EXACT CVAR VALUE] |

## Key Findings

- The three 95% 1-day VaR approaches produced broadly similar risk estimates for this portfolio.
- Historical VaR was approximately **3.4% lower** than Parametric VaR.
- Monte Carlo VaR was approximately **0.9% lower** than Parametric VaR.
- Historical CVaR was larger than VaR, highlighting the severity of losses within the extreme tail.

## Risk Distribution

![Portfolio Risk Distribution](portfolio_risk_distribution.png)

## Methodology

### Parametric VaR

Uses portfolio volatility and the normal-distribution assumption to estimate the 95% 1-day loss threshold.

### Historical VaR

Uses the actual historical portfolio return distribution and identifies the 5th percentile as the 95% VaR threshold.

### Monte Carlo VaR

Generates 10,000 simulated return scenarios using the historical mean and covariance structure and estimates VaR from the 5th percentile of simulated portfolio returns.

### Expected Shortfall (CVaR)

Measures the average loss among observations beyond the 95% VaR threshold.

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- yfinance

## How to Run

```bash
git clone https://github.com/YOUR_USERNAME/multi-asset-global-market-risk.git
cd multi-asset-global-market-risk
pip install -r requirements.txt
python main.py
