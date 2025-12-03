"""
BTC Slope Probability Strategy Backtest
Recreating TrendSpider strategy using vectorbt
"""

import requests
import pandas as pd
import numpy as np
import vectorbt as vbt
from datetime import datetime, timezone
from typing import Optional, Dict
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class BTCSlopeBacktest:
    """Backtest for BTC Slope Probability based strategy"""
    
    API_BASE = "https://ts.marbell.com"
    LIMIT = 10000
    
    ENDPOINTS = {
        4: 'btc-slope-1h-h4',
        12: 'btc-slope-1h-h12',
        24: 'btc-slope-1h-h24',
        60: 'btc-slope-1h-h60',
    }
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {'x-api-key': api_key}
        self.data: Dict[int, pd.DataFrame] = {}
        self.combined_df: Optional[pd.DataFrame] = None
    
    def fetch_data(self, horizon: int) -> pd.DataFrame:
        """Fetch data from API for specified horizon"""
        endpoint = self.ENDPOINTS.get(horizon)
        if not endpoint:
            raise ValueError(f"Unknown horizon: {horizon}")
        
        url = f"{self.API_BASE}/{endpoint}?limit={self.LIMIT}&expand=false"
        
        try:
            resp = requests.get(url, headers=self.headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            raise RuntimeError(f"Error fetching data (h={horizon}): {e}")
        
        if not isinstance(data, list) or not data:
            return pd.DataFrame()
        
        df = pd.DataFrame(data)
        df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        df['probability'] = pd.to_numeric(df['probability'], errors='coerce')
        
        if 'close_now' in df.columns:
            df['close_now'] = pd.to_numeric(df['close_now'], errors='coerce')
        
        df = df.sort_values('datetime').reset_index(drop=True)
        return df
    
    def fetch_all(self) -> pd.DataFrame:
        """Fetch and combine all data"""
        print("Loading data...")
        
        for h in [4, 12, 24, 60]:
            print(f"  Loading {h}h horizon...")
            self.data[h] = self.fetch_data(h)
            print(f"    Received {len(self.data[h])} records")
        
        # Combine data by time
        dfs = []
        for h, df in self.data.items():
            if df.empty:
                continue
            temp = df[['datetime', 'probability']].copy()
            temp = temp.rename(columns={'probability': f'prob_{h}h'})
            
            # Add price only from first horizon
            if h == 4 and 'close_now' in df.columns:
                temp['close'] = df['close_now']
            
            temp = temp.set_index('datetime')
            dfs.append(temp)
        
        if not dfs:
            raise RuntimeError("No data for analysis")
        
        # Combine
        combined = dfs[0]
        for df in dfs[1:]:
            combined = combined.join(df, how='outer')
        
        combined = combined.sort_index()
        
        # Fill gaps with forward fill
        combined = combined.ffill()
        combined = combined.dropna()
        
        self.combined_df = combined
        print(f"\nCombined data: {len(combined)} records")
        print(f"Period: {combined.index[0]} - {combined.index[-1]}")
        
        return combined
    
    def run_backtest(
        self,
        # Entry conditions (all must be met)
        entry_4h: float = 0.9,
        entry_12h: float = 0.8,
        entry_24h: float = 0.7,
        entry_60h: float = 0.6,
        # Exit conditions (any met)
        exit_4h: float = 0.65,
        exit_12h: float = 0.5,
        # Parameters
        init_cash: float = 10000,
        fees: float = 0.001,  # 0.1% fee
    ):
        """
        Run strategy backtest
        
        Entry: ALL conditions must be true
        - P(4h) > entry_4h
        - P(12h) > entry_12h
        - P(24h) > entry_24h
        - P(60h) > entry_60h
        
        Exit: ANY condition is true
        - P(4h) < exit_4h
        - P(12h) < exit_12h
        """
        if self.combined_df is None:
            self.fetch_all()
        
        df = self.combined_df.copy()
        
        print(f"\n=== Strategy Parameters ===")
        print(f"Entry: P(4h)>{entry_4h}, P(12h)>{entry_12h}, P(24h)>{entry_24h}, P(60h)>{entry_60h}")
        print(f"Exit: P(4h)<{exit_4h} OR P(12h)<{exit_12h}")
        print(f"Initial capital: ${init_cash:,.2f}")
        print(f"Fee: {fees*100:.2f}%")
        
        # Price
        close = df['close']
        
        # Entry signal: all conditions must be met
        entry_signal = (
            (df['prob_4h'] > entry_4h) &
            (df['prob_12h'] > entry_12h) &
            (df['prob_24h'] > entry_24h) &
            (df['prob_60h'] > entry_60h)
        )
        
        # Exit signal: any condition is met
        exit_signal = (
            (df['prob_4h'] < exit_4h) |
            (df['prob_12h'] < exit_12h)
        )
        
        print(f"\nEntry signals: {entry_signal.sum()}")
        print(f"Exit signals: {exit_signal.sum()}")
        
        # Запускаем бэктест с vectorbt
        portfolio = vbt.Portfolio.from_signals(
            close=close,
            entries=entry_signal,
            exits=exit_signal,
            init_cash=init_cash,
            fees=fees,
            freq='1h',
        )
        
        # Statistics
        stats = portfolio.stats()
        
        print("\n=== Backtest Results ===")
        print(stats.to_string())
        
        # Additional information
        trades = portfolio.trades.records_readable
        if len(trades) > 0:
            print(f"\n=== Trade Information ===")
            print(f"Total trades: {len(trades)}")
            
            winning = trades[trades['PnL'] > 0]
            losing = trades[trades['PnL'] <= 0]
            
            print(f"Winning: {len(winning)} ({len(winning)/len(trades)*100:.1f}%)")
            print(f"Losing: {len(losing)} ({len(losing)/len(trades)*100:.1f}%)")
            
            if len(winning) > 0:
                print(f"Average win: ${winning['PnL'].mean():.2f}")
            if len(losing) > 0:
                print(f"Average loss: ${losing['PnL'].mean():.2f}")
            
            print(f"\nLast 10 trades:")
            print(trades.tail(10).to_string())
        
        return portfolio, stats, trades
    
    def plot_results(self, portfolio, filename: str = 'backtest_results.html'):
        """Plot backtest results"""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # Create custom chart instead of standard vectorbt
        df = self.combined_df.copy()
        
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.4, 0.3, 0.3],
            subplot_titles=('Portfolio Value & BTC Price', 'Probability Signals', 'Drawdown')
        )
        
        # Equity curve
        equity = portfolio.value()
        fig.add_trace(
            go.Scatter(x=equity.index, y=equity.values, name='Portfolio', line=dict(color='#00ff00', width=2)),
            row=1, col=1
        )
        
        # BTC Price (normalized)
        btc_norm = df['close'] / df['close'].iloc[0] * equity.iloc[0]
        fig.add_trace(
            go.Scatter(x=df.index, y=btc_norm.values, name='BTC (normalized)', line=dict(color='#ffd700', width=1), opacity=0.7),
            row=1, col=1
        )
        
        # Probability signals
        for h, color in [(4, 'aqua'), (12, '#00e676'), (24, 'orange'), (60, 'violet')]:
            fig.add_trace(
                go.Scatter(x=df.index, y=df[f'prob_{h}h'], name=f'P({h}h)', line=dict(color=color, width=1)),
                row=2, col=1
            )
        
        # Drawdown
        dd = portfolio.drawdown() * 100
        fig.add_trace(
            go.Scatter(x=dd.index, y=dd.values, name='Drawdown %', fill='tozeroy', 
                      line=dict(color='#ff4444'), fillcolor='rgba(255, 68, 68, 0.3)'),
            row=3, col=1
        )
        
        fig.update_layout(
            title='BTC Slope Strategy Backtest Results',
            template='plotly_dark',
            height=900,
            showlegend=True,
            hovermode='x unified'
        )
        
        fig.update_yaxes(title_text='Value ($)', row=1, col=1)
        fig.update_yaxes(title_text='Probability', range=[0, 1], row=2, col=1)
        fig.update_yaxes(title_text='Drawdown (%)', row=3, col=1)
        
        fig.write_html(filename)
        print(f"\nChart saved to {filename}")
        return fig
    
    def optimize(
        self,
        entry_4h_range: tuple = (0.85, 0.95, 0.05),
        entry_12h_range: tuple = (0.7, 0.9, 0.1),
        exit_4h_range: tuple = (0.5, 0.7, 0.1),
        exit_12h_range: tuple = (0.4, 0.6, 0.1),
        init_cash: float = 10000,
        fees: float = 0.001,
    ):
        """
        Optimize strategy parameters
        """
        if self.combined_df is None:
            self.fetch_all()
        
        df = self.combined_df.copy()
        close = df['close']
        
        # Create parameter grid
        entry_4h_vals = np.arange(*entry_4h_range)
        entry_12h_vals = np.arange(*entry_12h_range)
        exit_4h_vals = np.arange(*exit_4h_range)
        exit_12h_vals = np.arange(*exit_12h_range)
        
        print(f"\n=== Parameter Optimization ===")
        print(f"Entry 4h: {entry_4h_vals}")
        print(f"Entry 12h: {entry_12h_vals}")
        print(f"Exit 4h: {exit_4h_vals}")
        print(f"Exit 12h: {exit_12h_vals}")
        
        results = []
        
        total = len(entry_4h_vals) * len(entry_12h_vals) * len(exit_4h_vals) * len(exit_12h_vals)
        print(f"\nTotal combinations: {total}")
        
        i = 0
        for e4 in entry_4h_vals:
            for e12 in entry_12h_vals:
                for x4 in exit_4h_vals:
                    for x12 in exit_12h_vals:
                        i += 1
                        
                        # Entry signal
                        entry_signal = (
                            (df['prob_4h'] > e4) &
                            (df['prob_12h'] > e12) &
                            (df['prob_24h'] > 0.7) &  # Fixed
                            (df['prob_60h'] > 0.6)
                        )
                        
                        # Exit signal
                        exit_signal = (
                            (df['prob_4h'] < x4) |
                            (df['prob_12h'] < x12)
                        )
                        
                        if entry_signal.sum() == 0:
                            continue
                        
                        try:
                            portfolio = vbt.Portfolio.from_signals(
                                close=close,
                                entries=entry_signal,
                                exits=exit_signal,
                                init_cash=init_cash,
                                fees=fees,
                                freq='1h',
                            )
                            
                            results.append({
                                'entry_4h': e4,
                                'entry_12h': e12,
                                'exit_4h': x4,
                                'exit_12h': x12,
                                'total_return': portfolio.total_return(),
                                'sharpe': portfolio.sharpe_ratio(),
                                'max_dd': portfolio.max_drawdown(),
                                'win_rate': portfolio.trades.win_rate(),
                                'num_trades': portfolio.trades.count(),
                            })
                        except Exception as e:
                            pass
                        
                        if i % 50 == 0:
                            print(f"  Processed {i}/{total}...")
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('total_return', ascending=False)
        
        print("\n=== Top 10 combinations by return ===")
        print(results_df.head(10).to_string())
        
        return results_df


def main():
    """Usage example"""
    API_KEY = os.getenv('API_KEY')
    if not API_KEY:
        raise ValueError("API_KEY not found in environment. Please set it in .env file.")
    
    backtest = BTCSlopeBacktest(api_key=API_KEY)
    
    # Load data
    backtest.fetch_all()
    
    # Run backtest with parameters from screenshot
    portfolio, stats, trades = backtest.run_backtest(
        # Entry conditions from screenshot
        entry_4h=0.9,
        entry_12h=0.8,
        entry_24h=0.7,
        entry_60h=0.6,
        # Exit conditions from screenshot
        exit_4h=0.65,
        exit_12h=0.5,
        # Parameters
        init_cash=10000,
        fees=0.0,  # No fee for comparison
    )
    
    # Save chart
    fig = backtest.plot_results(portfolio, 'backtest_results.html')
    fig.show()
    
    # Try optimization
    print("\n" + "="*60)
    print("STARTING OPTIMIZATION...")
    print("="*60)
    
    results = backtest.optimize(
        entry_4h_range=(0.8, 0.99, 0.05),
        entry_12h_range=(0.7, 0.95, 0.05),
        exit_4h_range=(0.3, 0.7, 0.1),
        exit_12h_range=(0.2, 0.6, 0.1),
        init_cash=10000,
        fees=0.0,
    )
    
    # Run with best parameters
    if not results.empty:
        best = results.iloc[0]
        print("\n" + "="*60)
        print("BACKTEST WITH BEST PARAMETERS")
        print("="*60)
        
        portfolio_best, stats_best, trades_best = backtest.run_backtest(
            entry_4h=best['entry_4h'],
            entry_12h=best['entry_12h'],
            entry_24h=0.7,
            entry_60h=0.6,
            exit_4h=best['exit_4h'],
            exit_12h=best['exit_12h'],
            init_cash=10000,
            fees=0.0,
        )
        
        fig_best = backtest.plot_results(portfolio_best, 'backtest_best.html')
        fig_best.show()


if __name__ == '__main__':
    main()
