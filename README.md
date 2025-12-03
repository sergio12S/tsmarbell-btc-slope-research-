# BTC Slope Probability Indicator

## The Smartest Way to Read the Bitcoin Trend

> 🔗 **Try the indicator:** [BTC 1H Trend AI on TsMarbell](https://ts.marbell.com/indicators/btc-1h-trend-ai?via=aipricepatterns)

An advanced, machine-learned indicator that transforms hourly Binance data into clear, confidence-scored signals, anticipating trend continuation or exhaustion up to 60 hours ahead.

**It does not guess a future price** — it estimates how durable the current trend looks compared with historical slope patterns that either carried forward or failed. Accuracy stats and the equity curve you see here originate from a walk-forward validation harness that retrains before scoring each new hour.

---

## 🎯 How It Works

Every hour the model ingests fresh market structure, re-computes the Slope-derived trend, and delivers a probability that Bitcoin holds above or below the line over the next 60-hour horizon.

### 1. Analyze Slope Geometry
The model inspects short, medium, and long horizon angles to quantify momentum strength and direction shifts.

### 2. Detect Acceleration and Exhaustion
Gradient features capture acceleration bursts, deceleration, and early reversal signatures before price confirms them.

### 3. Forecast Trend Confidence
Outputs a probability that BTC will stay above its AI trend line and converts it into a clear trading signal.

**In plain language:** it answers one question — *"How likely is it that the trend you see right now stays intact for the next 60 hours?"* It compares the current slope geometry with historical segments that either sustained or broke, then reports the odds.

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| **Hourly Updates** | ✅ Real-time inference with automatic TimescaleDB ingestion |
| **Backtested Accuracy** | 75.3% |
| **Precision/Recall** | ~0.75 balanced for both trend continuation and fade classes |

---

## 📈 Backtest Results

Our strategy backtest demonstrates statistically significant alpha generation:

| Metric | Strategy | Buy & Hold |
|--------|----------|------------|
| **Total Return** | 54.48% | 38.69% |
| **Alpha** | +15.79% | — |
| **Sharpe Ratio** | 2.14 | — |
| **Max Drawdown** | 7.57% | — |
| **Win Rate** | 68.1% | — |
| **Total Trades** | 185 | — |

### Statistical Significance Tests

All 4 statistical tests passed (p < 0.05):

| Test | Result | Description |
|------|--------|-------------|
| ✅ **Monte Carlo** | p < 0.001 | Strategy beats 99%+ of random entries |
| ✅ **Bootstrap** | 95% CI > 0 | Consistent positive returns |
| ✅ **Walk-Forward** | 5/5 profitable | Robust out-of-sample performance |
| ✅ **Permutation** | p < 0.001 | Signals have real predictive power |

---

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd tsmarbell
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root:

```bash
# .env
API_KEY=your_api_key_here
```

> ⚠️ **Important:** Never commit your `.env` file to version control. It's already in `.gitignore`.

### 3. Install Dependencies

```bash
pip install requests pandas numpy plotly vectorbt scipy tqdm python-dotenv
```

---

## 📡 API Reference

### Base URL
```
https://ts.marbell.com
```

### Authentication
All requests require an API key in the header:
```
x-api-key: your_api_key_here
```

### Endpoints

| Endpoint | Horizon | Description |
|----------|---------|-------------|
| `/btc-slope-1h-h4` | 4 hours | Short-term trend probability |
| `/btc-slope-1h-h12` | 12 hours | Medium-term trend probability |
| `/btc-slope-1h-h24` | 24 hours | Daily trend probability |
| `/btc-slope-1h-h60` | 60 hours | Long-term trend probability |

### Example Request

```bash
curl -X GET "https://ts.marbell.com/btc-slope-1h-h4?limit=1000" \
  -H "x-api-key: your_api_key_here"
```

### Response Format

```json
[
  {
    "timestamp": "2024-01-15T12:00:00Z",
    "probability": 0.847,
    "close_now": 42350.5,
    "slope_current": 0.0023,
    "interval": "1h"
  }
]
```

| Field | Type | Description |
|-------|------|-------------|
| `timestamp` | string | ISO 8601 timestamp |
| `probability` | float | Trend continuation probability (0-1) |
| `close_now` | float | Current BTC price (USD) |
| `slope_current` | float | Current slope value |
| `interval` | string | Data interval |

---

## 🛠️ Usage Examples

### Python: Fetch Indicator Data

```python
from btc_slope_probability import BTCSlopeProbability
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv('API_KEY')

# Create indicator instance
indicator = BTCSlopeProbability(
    api_key=API_KEY,
    show_4h=True,
    show_12h=True,
    show_24h=True,
    show_60h=True,
)

# Fetch and display latest signals
indicator.fetch_all()
signals = indicator.get_latest_signals()

for horizon, signal in signals.items():
    print(f"{horizon}h: {signal['signal']} (prob={signal['probability']:.4f})")

# Save interactive chart
indicator.save_plot('btc_slope_probability.html')
```

### Python: Run Backtest

```python
from backtest_strategy import BTCSlopeBacktest
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv('API_KEY')

# Initialize backtest
backtest = BTCSlopeBacktest(api_key=API_KEY)

# Run with optimized parameters
portfolio, stats, trades = backtest.run_backtest(
    entry_4h=0.8,
    entry_12h=0.8,
    entry_24h=0.7,
    entry_60h=0.6,
    exit_4h=0.3,
    exit_12h=0.4,
    init_cash=10000,
    fees=0.001,  # 0.1% fee
)

# Save results
backtest.plot_results(portfolio, 'backtest_results.html')
```

---

## 📁 Project Structure

```
tsmarbell/
├── .env                              # API key (not in git)
├── .gitignore                        # Git ignore rules
├── README.md                         # This file
├── btc_slope_probability.py          # Indicator visualization
├── backtest_strategy.py              # VectorBT backtesting
├── strategy_significance_research.ipynb    # Statistical analysis (EN)
└── strategy_significance_research_RU.ipynb # Statistical analysis (RU)
```

---

## 📓 Jupyter Notebooks

### Statistical Significance Research

The notebooks contain comprehensive statistical validation of the strategy:

1. **Monte Carlo Simulation** — Compares strategy vs random entries
2. **Bootstrap Analysis** — Confidence intervals for returns
3. **Walk-Forward Analysis** — Out-of-sample validation
4. **Permutation Test** — Signal predictive power validation
5. **T-Test** — Strategy vs Buy & Hold comparison

To run the notebooks:

```bash
jupyter notebook strategy_significance_research.ipynb
```

---

## 🎛️ Strategy Parameters

### Entry Conditions (ALL must be met)
| Parameter | Optimized Value | Description |
|-----------|-----------------|-------------|
| P(4h) | > 0.8 | Short-term probability |
| P(12h) | > 0.8 | Medium-term probability |
| P(24h) | > 0.7 | Daily probability |
| P(60h) | > 0.6 | Long-term probability |

### Exit Conditions (ANY triggers exit)
| Parameter | Optimized Value | Description |
|-----------|-----------------|-------------|
| P(4h) | < 0.3 | Short-term reversal |
| P(12h) | < 0.4 | Medium-term reversal |

---

## ⚠️ Disclaimer

This software is for educational and research purposes only. Past performance does not guarantee future results. Cryptocurrency trading involves substantial risk of loss. Always conduct your own research and consider your risk tolerance before trading.

---

## 📜 License

MIT License

---

## 🤝 Contact

For API access and inquiries, contact the development team.
