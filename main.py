import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm


# ============================================================
# STEP 1: FETCH MARKET DATA
# ============================================================

def fetch_market_data(
    tickers,
    start_date="2021-01-01",
    end_date="2026-08-01"
):
    print("Fetching market data from Yahoo Finance...")

    df = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False
    )

    # Handle different yfinance formats
    if "Close" in df.columns:
        data = df["Close"]
    elif "Adj Close" in df.columns:
        data = df["Adj Close"]
    else:
        data = df

    data = data.dropna()

    # Calculate daily log returns
    log_returns = np.log(data / data.shift(1)).dropna()

    return log_returns


# ============================================================
# STEP 2: PARAMETRIC VAR
# ============================================================

def calculate_parametric_var(
    returns,
    weights,
    portfolio_value,
    confidence=0.95
):
    # Covariance matrix
    covariance_matrix = returns.cov()

    # Portfolio variance
    portfolio_variance = np.dot(
        weights.T,
        np.dot(covariance_matrix, weights)
    )

    # Portfolio volatility
    portfolio_volatility = np.sqrt(portfolio_variance)

    # 95% one-tailed normal z-score
    z_score = norm.ppf(confidence)

    # Parametric VaR
    parametric_var = (
        portfolio_value
        * z_score
        * portfolio_volatility
    )

    return parametric_var, portfolio_volatility


# ============================================================
# STEP 3: HISTORICAL VAR + CVAR
# ============================================================

def calculate_historical_var_cvar(
    returns,
    weights,
    portfolio_value,
    confidence=0.95
):
    # Calculate daily portfolio returns
    portfolio_returns = returns.dot(weights)

    # 95% confidence = 5th percentile
    cutoff_percentile = (1 - confidence) * 100

    var_percentile = np.percentile(
        portfolio_returns,
        cutoff_percentile
    )

    # Returns beyond the VaR threshold
    tail_returns = portfolio_returns[
        portfolio_returns <= var_percentile
    ]

    # Average loss in the worst 5%
    cvar_percentile = tail_returns.mean()

    # Convert percentage losses to dollar losses
    historical_var = (
        abs(var_percentile)
        * portfolio_value
    )

    historical_cvar = (
        abs(cvar_percentile)
        * portfolio_value
    )

    return (
        historical_var,
        historical_cvar,
        portfolio_returns
    )


# ============================================================
# STEP 4: MONTE CARLO VAR
# ============================================================

def calculate_monte_carlo_var(
    returns,
    weights,
    portfolio_value,
    num_simulations=10000,
    confidence=0.95
):
    # Make simulation reproducible
    np.random.seed(42)

    # Historical mean returns
    mean_returns = returns.mean().values

    # Historical covariance matrix
    covariance_matrix = returns.cov().values

    weights_array = weights.values

    # Cholesky decomposition
    cholesky_matrix = np.linalg.cholesky(
        covariance_matrix
    )

    # Generate independent normal random shocks
    random_shocks = np.random.normal(
        size=(
            len(weights_array),
            num_simulations
        )
    )

    # Introduce historical correlations
    correlated_shocks = (
        cholesky_matrix @ random_shocks
    )

    # Simulated asset returns
    simulated_returns = (
        mean_returns.reshape(-1, 1)
        + correlated_shocks
    )

    # Simulated portfolio returns
    simulated_portfolio_returns = (
        weights_array @ simulated_returns
    )

    # 5th percentile for 95% VaR
    cutoff_percentile = (1 - confidence) * 100

    monte_carlo_percentile = np.percentile(
        simulated_portfolio_returns,
        cutoff_percentile
    )

    # Convert to dollar VaR
    monte_carlo_var = (
        abs(monte_carlo_percentile)
        * portfolio_value
    )

    return monte_carlo_var


# ============================================================
# STEP 5: MAIN ANALYSIS
# ============================================================

def main():

    # --------------------------------------------------------
    # Portfolio
    # --------------------------------------------------------

    tickers = [
        "^GSPC",   # S&P 500
        "^NSEI",   # NIFTY 50
        "CL=F",    # Crude Oil Futures
        "GC=F"     # Gold Futures
    ]

    weights_dict = {
        "^GSPC": 0.35,
        "^NSEI": 0.35,
        "CL=F": 0.15,
        "GC=F": 0.15
    }

    portfolio_value = 1_000_000
    confidence = 0.95

    # --------------------------------------------------------
    # Fetch market data
    # --------------------------------------------------------

    log_returns = fetch_market_data(tickers)

    # Align weights with downloaded columns
    weights = pd.Series(weights_dict)[log_returns.columns]

    # --------------------------------------------------------
    # Calculate Parametric VaR
    # --------------------------------------------------------

    parametric_var, portfolio_volatility = (
        calculate_parametric_var(
            log_returns,
            weights,
            portfolio_value,
            confidence
        )
    )

    # --------------------------------------------------------
    # Calculate Historical VaR + CVaR
    # --------------------------------------------------------

    historical_var, historical_cvar, portfolio_returns = (
        calculate_historical_var_cvar(
            log_returns,
            weights,
            portfolio_value,
            confidence
        )
    )

    # --------------------------------------------------------
    # Calculate Monte Carlo VaR
    # --------------------------------------------------------

    monte_carlo_var = calculate_monte_carlo_var(
        log_returns,
        weights,
        portfolio_value,
        num_simulations=10_000,
        confidence=confidence
    )

    # ========================================================
    # RISK REPORT
    # ========================================================

    print("\n" + "=" * 65)
    print("           MULTI-ASSET GLOBAL RISK REPORT")
    print("              $1,000,000 PORTFOLIO")
    print("=" * 65)

    print(
        "Daily Portfolio Volatility       :",
        round(portfolio_volatility * 100, 2),
        "%"
    )

    print(
        "Annualized Volatility (252d)     :",
        round(
            portfolio_volatility
            * np.sqrt(252)
            * 100,
            2
        ),
        "%"
    )

    print("-" * 65)

    print(
        "Parametric VaR (95%, 1-Day)      : $",
        round(parametric_var, 2)
    )

    print(
        "Historical VaR (95%, 1-Day)      : $",
        round(historical_var, 2)
    )

    print(
        "Monte Carlo VaR (95%, 1-Day)     : $",
        round(monte_carlo_var, 2)
    )

    print(
        "Historical CVaR / ES (95%)       : $",
        round(historical_cvar, 2)
    )

    print("=" * 65)

    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    historical_difference = (
        (historical_var - parametric_var)
        / parametric_var
    ) * 100

    monte_carlo_difference = (
        (monte_carlo_var - parametric_var)
        / parametric_var
    ) * 100

    print("\nMODEL COMPARISON")
    print("-" * 65)

    if historical_difference < 0:
        print(
            "Historical VaR is",
            round(abs(historical_difference), 1),
            "% lower than Parametric VaR."
        )
    else:
        print(
            "Historical VaR is",
            round(historical_difference, 1),
            "% higher than Parametric VaR."
        )

    if monte_carlo_difference < 0:
        print(
            "Monte Carlo VaR is",
            round(abs(monte_carlo_difference), 1),
            "% lower than Parametric VaR."
        )
    else:
        print(
            "Monte Carlo VaR is",
            round(monte_carlo_difference, 1),
            "% higher than Parametric VaR."
        )

    print("\n[KEY INSIGHT]")

    print(
        "The three VaR approaches produce broadly similar "
        "95% one-day risk estimates for this portfolio."
    )

    print(
        "CVaR is larger than VaR, showing the severity "
        "of losses within the extreme tail."
    )

    # ========================================================
    # STEP 6: RISK DISTRIBUTION GRAPH
    # ========================================================

    pnl = portfolio_returns * portfolio_value

    plt.figure(figsize=(11, 7))

    # --------------------------------------------------------
    # Historical P&L Distribution
    # --------------------------------------------------------

    plt.hist(
        pnl,
        bins=50,
        alpha=0.65,
        color="steelblue",
        label="Daily Profit / Loss"
    )

    # --------------------------------------------------------
    # Parametric VaR
    # Orange = Parametric
    # --------------------------------------------------------

    plt.axvline(
        -parametric_var,
        color="orange",
        linestyle=":",
        linewidth=2.5,
        label="Parametric VaR"
    )

    # --------------------------------------------------------
    # Historical VaR
    # Green = Historical
    # --------------------------------------------------------

    plt.axvline(
        -historical_var,
        color="green",
        linestyle="--",
        linewidth=2.5,
        label="Historical VaR"
    )

    # --------------------------------------------------------
    # Monte Carlo VaR
    # Purple = Monte Carlo
    # --------------------------------------------------------

    plt.axvline(
        -monte_carlo_var,
        color="purple",
        linestyle="-.",
        linewidth=2.5,
        label="Monte Carlo VaR"
    )

    # --------------------------------------------------------
    # Historical CVaR / Expected Shortfall
    # Red = CVaR
    # --------------------------------------------------------

    plt.axvline(
        -historical_cvar,
        color="red",
        linestyle="-",
        linewidth=2.5,
        label="Historical CVaR / ES"
    )

    # --------------------------------------------------------
    # Chart formatting
    # --------------------------------------------------------

    plt.title(
        "Global Multi-Asset Portfolio 1-Day Risk Distribution"
    )

    plt.xlabel(
        "Daily Profit / Loss ($)"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.legend(
        loc="upper left"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    # Save high-resolution image
    plt.savefig(
        "portfolio_risk_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(
        "\nRisk chart saved as "
        "'portfolio_risk_distribution.png'."
    )


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()