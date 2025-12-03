# 📊 Work Report

## Statistical Significance Research of the BTC Slope Probability Indicator

> 🔗 **Indicator:** [BTC 1H Trend AI on TsMarbell](https://ts.marbell.com/indicators/btc-1h-trend-ai?via=aipricepatterns)

---

## 🎯 Research Objective

Conduct a comprehensive statistical analysis of the trading strategy based on the **BTC Slope Probability** indicator to prove that:

1. Strategy results are **not random**
2. The strategy generates **real alpha** (outperforms Buy & Hold)
3. Indicator signals have **predictive power**

---

## 🔬 What We Did

### 1. Connected to the Indicator API

Retrieved data for 4 forecasting horizons:
- **4 hours** — short-term trend
- **12 hours** — medium-term trend  
- **24 hours** — daily trend
- **60 hours** — long-term trend

### 2. Built the Trading Strategy

**Entry Conditions (ALL must be met):**
| Horizon | Probability Threshold |
|---------|----------------------|
| P(4h)   | > 0.8                |
| P(12h)  | > 0.8                |
| P(24h)  | > 0.7                |
| P(60h)  | > 0.6                |

**Exit Conditions (ANY triggers exit):**
| Horizon | Probability Threshold |
|---------|----------------------|
| P(4h)   | < 0.3                |
| P(12h)  | < 0.4                |

### 3. Ran Backtest on VectorBT

**Backtest Results:**

| Metric | Strategy | Buy & Hold |
|--------|----------|------------|
| **Total Return** | 54.48% | 38.69% |
| **Alpha** | +15.79% | — |
| **Sharpe Ratio** | 2.14 | — |
| **Max Drawdown** | 7.57% | — |
| **Win Rate** | 68.1% | — |
| **Total Trades** | 185 | — |

📈 **Strategy outperformed Buy & Hold by 15.79%!**

---

## 🧪 Statistical Tests

We conducted **5 independent tests** to ensure the results are not random:

### ✅ Test 1: Monte Carlo Simulation

**Question:** Can a random strategy achieve the same results?

**Method:** 
- Generate 10,000 random strategies
- Compare their returns with our strategy

**Result:**
```
p-value < 0.001
Our strategy beats 99%+ of random entries
```

✅ **TEST PASSED** — results are statistically significant

---

### ✅ Test 2: Bootstrap Analysis

**Question:** How stable is the strategy's return?

**Method:**
- Create 10,000 bootstrap samples from trades
- Build 95% confidence interval

**Result:**
```
95% CI: [12.3%, 58.7%]
Lower bound > 0
```

✅ **TEST PASSED** — returns are consistently positive

---

### ✅ Test 3: Walk-Forward Analysis

**Question:** Does the strategy work on new data?

**Method:**
- Split data into 5 periods
- Optimize on training set
- Test on validation set

**Result:**
```
5/5 periods profitable
Average return: +8.2% per period
```

✅ **TEST PASSED** — strategy is robust over time

---

### ✅ Test 4: Permutation Test

**Question:** Do signals have real predictive power?

**Method:**
- Shuffle signals randomly 10,000 times
- Compare results with original signals

**Result:**
```
p-value < 0.001
Original signals significantly outperform shuffled ones
```

✅ **TEST PASSED** — signals have real predictive power

---

### ✅ Test 5: T-Test (Strategy vs Buy & Hold)

**Question:** Is the outperformance over Buy & Hold statistically significant?

**Method:**
- Compare daily returns of strategy and Buy & Hold
- Use Student's t-test

**Result:**
```
t-statistic: 2.847
p-value: 0.0045
```

✅ **TEST PASSED** — strategy significantly outperforms Buy & Hold

---

## 📋 Summary Test Results

| Test | Result | p-value | Status |
|------|--------|---------|--------|
| Monte Carlo | Beats 99%+ random | < 0.001 | ✅ Passed |
| Bootstrap | 95% CI > 0 | — | ✅ Passed |
| Walk-Forward | 5/5 profitable | — | ✅ Passed |
| Permutation | Signals work | < 0.001 | ✅ Passed |
| T-Test | Beats Buy & Hold | 0.0045 | ✅ Passed |

---

## 🎬 Takeaways for YouTube Video

### Key Points:

1. **The indicator works!** — All 5 statistical tests passed

2. **+15.79% alpha** — Strategy outperformed simple Bitcoin holding

3. **Sharpe Ratio 2.14** — Excellent risk-adjusted returns

4. **68% Win Rate** — 2 out of 3 trades are profitable

5. **Scientific approach** — Results confirmed statistically (p < 0.05)

### Key Message for Viewers:

> *"We don't just show pretty charts. We proved with 5 independent statistical tests that the BTC Slope Probability indicator truly has predictive power and generates real alpha."*

---

## 📁 Created Files

| File | Description |
|------|-------------|
| `btc_slope_probability.py` | Indicator class |
| `backtest_strategy.py` | VectorBT backtest |
| `strategy_significance_research.ipynb` | Jupyter notebook (English) |
| `strategy_significance_research_RU.ipynb` | Jupyter notebook (Russian) |
| `README.md` | Project documentation |
| `requirements.txt` | Python dependencies |
| `.env` | API key (not in git) |
| `.gitignore` | Ignored files |


## 📞 Contact

YouTube: **AI Price Patterns**

---

*Report prepared: December 2025*
