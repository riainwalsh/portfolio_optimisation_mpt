
import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

def download_returns(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    rets = data.pct_change().dropna()
    return rets

def random_portfolios(mu, cov, n=20000, rf=0.0, seed=42):
    rng = np.random.default_rng(seed)
    w = rng.random((n, len(mu)))
    w = (w.T / w.sum(axis=1)).T
    port_mu = w @ mu
    port_sd = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    sharpe = (port_mu - rf) / (port_sd + 1e-9)
    return w, port_mu, port_sd, sharpe

def main(tickers, start, end):
    rets = download_returns(tickers, start, end)
    mu = rets.mean()*252
    cov = rets.cov()*252
    w, pmu, psd, sharpe = random_portfolios(mu.values, cov.values)
    i = sharpe.argmax()
    print("Max Sharpe:", sharpe[i], "Weights:", dict(zip(tickers, w[i])))
    # plot
    plt.figure()
    plt.scatter(psd, pmu, s=2)
    plt.scatter([psd[i]], [pmu[i]], s=40)
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Random Portfolios (MPT)")
    plt.savefig("efficient_scatter.png", dpi=150)
    print("Saved efficient_scatter.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=["AAPL","MSFT","NVDA"])
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()
    main(args.tickers, args.start, args.end)
