"""
BTC Slope Probability Indicator
Python version of TrendSpider indicator for analyzing BTC direction probability
"""

import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timezone
from typing import Optional, Dict, List
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class BTCSlopeProbability:
    """BTC Slope Probability Indicator"""
    
    API_BASE = "https://ts.marbell.com"
    LIMIT = 2_000
    
    # Horizon to endpoint mapping
    ENDPOINTS = {
        4: 'btc-slope-1h-h4',
        12: 'btc-slope-1h-h12',
        24: 'btc-slope-1h-h24',
        60: 'btc-slope-1h-h60',
    }
    
    # Color palette
    PALETTE = ['aqua', '#00e676', 'orange', 'violet', '#2196f3', '#ff9800', '#9c27b0', '#26a69a']
    
    def __init__(
        self,
        api_key: str,
        show_4h: bool = True,
        show_12h: bool = True,
        show_24h: bool = True,
        show_60h: bool = True,
        th_buy_4: float = 0.99,
        th_sell_4: float = 0.01,
        th_buy_12: float = 0.99,
        th_sell_12: float = 0.01,
        th_buy_24: float = 0.99,
        th_sell_24: float = 0.01,
        th_buy_60: float = 0.99,
        th_sell_60: float = 0.01,
        shade_zones: bool = True,
    ):
        self.api_key = api_key
        self.headers = {'x-api-key': api_key}
        
        # Display settings
        self.show = {4: show_4h, 12: show_12h, 24: show_24h, 60: show_60h}
        
        # Buy/sell thresholds
        self.th_buy = {4: th_buy_4, 12: th_buy_12, 24: th_buy_24, 60: th_buy_60}
        self.th_sell = {4: th_sell_4, 12: th_sell_12, 24: th_sell_24, 60: th_sell_60}
        
        # Colors for horizons
        self.colors = {4: self.PALETTE[0], 12: self.PALETTE[1], 24: self.PALETTE[2], 60: self.PALETTE[3]}
        
        self.shade_zones = shade_zones
        self.horizons = [4, 12, 24, 60]
        
        # Data
        self.data: Dict[int, pd.DataFrame] = {}
    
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
        
        if not isinstance(data, list):
            raise ValueError(f"Unexpected response format for h={horizon}")
        
        if not data:
            return pd.DataFrame(columns=['timestamp', 'probability', 'interval', 'close_now', 'slope_current'])
        
        df = pd.DataFrame(data)
        
        # Convert timestamp to datetime
        df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        df['probability'] = pd.to_numeric(df['probability'], errors='coerce')
        
        # Parse additional fields: price and slope
        if 'close_now' in df.columns:
            df['close_now'] = pd.to_numeric(df['close_now'], errors='coerce')
        else:
            df['close_now'] = np.nan
            
        if 'slope_current' in df.columns:
            df['slope_current'] = pd.to_numeric(df['slope_current'], errors='coerce')
        else:
            df['slope_current'] = np.nan
        
        # Sort by time
        df = df.sort_values('datetime').reset_index(drop=True)
        
        return df
    
    def fetch_all(self) -> Dict[int, pd.DataFrame]:
        """Fetch data for all enabled horizons"""
        for h in self.horizons:
            if self.show[h]:
                print(f"Loading data for {h}h horizon...")
                self.data[h] = self.fetch_data(h)
                print(f"  Received {len(self.data[h])} records")
        return self.data
    
    def plot(self, figsize: tuple = (1600, 1000), last_n: Optional[int] = None, show_price: bool = True):
        """
        Build interactive indicator chart with Plotly
        
        Args:
            figsize: Figure size (width, height) in pixels
            last_n: Show only last N points (None = all)
            show_price: Show BTC price chart
        """
        if not self.data:
            self.fetch_all()
        
        # Create subplots: price on top, probability below
        if show_price:
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.4, 0.6],
                subplot_titles=('BTC Price', 'Slope Probability')
            )
        else:
            fig = go.Figure()
        
        # Get price data from first available horizon
        price_data = None
        for h in self.horizons:
            if h in self.data and not self.data[h].empty:
                df_temp = self.data[h].copy()
                if last_n is not None and len(df_temp) > last_n:
                    df_temp = df_temp.tail(last_n).reset_index(drop=True)
                if 'close_now' in df_temp.columns and df_temp['close_now'].notna().any():
                    price_data = df_temp[['datetime', 'close_now']].dropna()
                    break
        
        # BTC price chart
        if show_price and price_data is not None and not price_data.empty:
            fig.add_trace(
                go.Scatter(
                    x=price_data['datetime'],
                    y=price_data['close_now'],
                    mode='lines',
                    name='BTC Price',
                    line=dict(color='#ffd700', width=2),
                ),
                row=1, col=1
            )
        
        # Determine row for probability
        prob_row = 2 if show_price else 1
        
        for h in self.horizons:
            if not self.show[h] or h not in self.data or self.data[h].empty:
                continue
            
            df = self.data[h].copy()
            
            if last_n is not None and len(df) > last_n:
                df = df.tail(last_n).reset_index(drop=True)
            
            x = df['datetime']
            y = df['probability']
            
            # Main probability line
            if show_price:
                fig.add_trace(
                    go.Scatter(
                        x=x, y=y,
                        mode='lines',
                        name=f'P ({h}h)',
                        line=dict(color=self.colors[h], width=1.5),
                        opacity=0.9
                    ),
                    row=prob_row, col=1
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=x, y=y,
                        mode='lines',
                        name=f'P ({h}h)',
                        line=dict(color=self.colors[h], width=1.5),
                        opacity=0.9
                    )
                )
            
            # Buy/sell zones
            if self.shade_zones:
                # Buy zone (above threshold)
                buy_mask = y >= self.th_buy[h]
                if buy_mask.any():
                    y_buy = y.where(buy_mask, np.nan)
                    if show_price:
                        fig.add_trace(
                            go.Scatter(
                                x=x, y=y_buy,
                                fill='tozeroy',
                                mode='none',
                                name=f'Zone BUY {h}h',
                                fillcolor='rgba(0, 255, 0, 0.15)',
                                showlegend=True
                            ),
                            row=prob_row, col=1
                        )
                    else:
                        fig.add_trace(
                            go.Scatter(
                                x=x, y=y_buy,
                                fill='tozeroy',
                                mode='none',
                                name=f'Zone BUY {h}h',
                                fillcolor='rgba(0, 255, 0, 0.15)',
                                showlegend=True
                            )
                        )
                
                # Sell zone (below threshold)
                sell_mask = y <= self.th_sell[h]
                if sell_mask.any():
                    y_sell = y.where(sell_mask, np.nan)
                    if show_price:
                        fig.add_trace(
                            go.Scatter(
                                x=x, y=y_sell,
                                fill='tonexty',
                                mode='none',
                                name=f'Zone SELL {h}h',
                                fillcolor='rgba(255, 0, 0, 0.15)',
                                showlegend=True
                            ),
                            row=prob_row, col=1
                        )
                    else:
                        fig.add_trace(
                            go.Scatter(
                                x=x, y=y_sell,
                                fill='tonexty',
                                mode='none',
                                name=f'Zone SELL {h}h',
                                fillcolor='rgba(255, 0, 0, 0.15)',
                                showlegend=True
                            )
                        )
        
        # Add horizontal lines for thresholds
        if show_price:
            # Линии 0 и 1
            fig.add_hline(y=0, line_color='#808080', line_width=0.5, row=prob_row, col=1)
            fig.add_hline(y=1, line_color='#808080', line_width=0.5, row=prob_row, col=1)
            # Threshold lines (take first active horizon)
            for h in self.horizons:
                if self.show[h]:
                    fig.add_hline(y=self.th_buy[h], line_color='#00ff00', line_dash='dash',
                                 line_width=0.7, opacity=0.5, row=prob_row, col=1)
                    fig.add_hline(y=self.th_sell[h], line_color='#ff0000', line_dash='dash',
                                 line_width=0.7, opacity=0.5, row=prob_row, col=1)
                    break
        else:
            fig.add_hline(y=0, line_color='#808080', line_width=0.5)
            fig.add_hline(y=1, line_color='#808080', line_width=0.5)
            for h in self.horizons:
                if self.show[h]:
                    fig.add_hline(y=self.th_buy[h], line_color='#00ff00', line_dash='dash',
                                 line_width=0.7, opacity=0.5)
                    fig.add_hline(y=self.th_sell[h], line_color='#ff0000', line_dash='dash',
                                 line_width=0.7, opacity=0.5)
                    break
        
        # Chart settings
        fig.update_layout(
            title=dict(
                text='BTC Slope Probability Indicator',
                font=dict(size=18, color='white'),
                x=0.5
            ),
            width=figsize[0],
            height=figsize[1],
            template='plotly_dark',
            hovermode='x unified',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor='rgba(0,0,0,0.5)'
            ),
            paper_bgcolor='#1e1e1e',
            plot_bgcolor='#1e1e1e',
        )
        
        if show_price:
            # Price chart settings
            fig.update_yaxes(title_text='Price (USD)', gridcolor='rgba(128,128,128,0.3)', row=1, col=1)
            # Probability chart settings
            fig.update_yaxes(title_text='Probability', range=[-0.05, 1.05], 
                           gridcolor='rgba(128,128,128,0.3)', row=2, col=1)
            fig.update_xaxes(gridcolor='rgba(128,128,128,0.3)', row=1, col=1)
            fig.update_xaxes(
                title_text='Time',
                gridcolor='rgba(128,128,128,0.3)',
                rangeslider=dict(visible=True),
                rangeselector=dict(
                    buttons=[
                        dict(count=1, label="1d", step="day", stepmode="backward"),
                        dict(count=7, label="7d", step="day", stepmode="backward"),
                        dict(count=1, label="1m", step="month", stepmode="backward"),
                        dict(count=3, label="3m", step="month", stepmode="backward"),
                        dict(step="all", label="All")
                    ]
                ),
                row=2, col=1
            )
        else:
            fig.update_yaxes(title_text='Probability', range=[-0.05, 1.05], 
                           gridcolor='rgba(128,128,128,0.3)')
            fig.update_xaxes(
                title_text='Time',
                gridcolor='rgba(128,128,128,0.3)',
                rangeslider=dict(visible=True),
                rangeselector=dict(
                    buttons=[
                        dict(count=1, label="1d", step="day", stepmode="backward"),
                        dict(count=7, label="7d", step="day", stepmode="backward"),
                        dict(count=1, label="1m", step="month", stepmode="backward"),
                        dict(count=3, label="3m", step="month", stepmode="backward"),
                        dict(step="all", label="All")
                    ]
                )
            )
        
        return fig
    
    def show_plot(self, figsize: tuple = (1600, 1000), last_n: Optional[int] = None, show_price: bool = True):
        """Show interactive chart"""
        fig = self.plot(figsize=figsize, last_n=last_n, show_price=show_price)
        fig.show()
        return fig
    
    def save_plot(self, filename: str = 'btc_slope_probability.html', 
                  figsize: tuple = (1600, 1000), last_n: Optional[int] = None, show_price: bool = True):
        """Save chart to HTML file"""
        fig = self.plot(figsize=figsize, last_n=last_n, show_price=show_price)
        fig.write_html(filename)
        print(f"Chart saved to {filename}")
        return fig
    
    def get_latest_signals(self) -> Dict[int, dict]:
        """Get latest signals for each horizon"""
        if not self.data:
            self.fetch_all()
        
        signals = {}
        for h in self.horizons:
            if not self.show[h] or h not in self.data or self.data[h].empty:
                continue
            
            df = self.data[h]
            last_row = df.iloc[-1]
            prob = last_row['probability']
            
            signal = 'NEUTRAL'
            if prob >= self.th_buy[h]:
                signal = 'BUY'
            elif prob <= self.th_sell[h]:
                signal = 'SELL'
            
            signals[h] = {
                'timestamp': last_row['datetime'],
                'probability': prob,
                'signal': signal,
                'th_buy': self.th_buy[h],
                'th_sell': self.th_sell[h],
                'price': last_row.get('close_now', None),
                'slope': last_row.get('slope_current', None),
            }
        
        return signals
    
    def to_dataframe(self, horizon: int) -> pd.DataFrame:
        """Get data as DataFrame for specified horizon"""
        if horizon not in self.data:
            self.data[horizon] = self.fetch_data(horizon)
        return self.data[horizon].copy()
    
    def get_combined_dataframe(self) -> pd.DataFrame:
        """Combine all data into one DataFrame"""
        if not self.data:
            self.fetch_all()
        
        dfs = []
        for h, df in self.data.items():
            if df.empty:
                continue
            temp = df[['datetime', 'probability']].copy()
            temp = temp.rename(columns={'probability': f'prob_{h}h'})
            temp = temp.set_index('datetime')
            dfs.append(temp)
        
        if not dfs:
            return pd.DataFrame()
        
        # Join by time
        combined = dfs[0]
        for df in dfs[1:]:
            combined = combined.join(df, how='outer')
        
        return combined.sort_index()


def main():
    """Usage example"""
    API_KEY = os.getenv('API_KEY')
    if not API_KEY:
        raise ValueError("API_KEY not found in environment. Please set it in .env file.")
    
    # Create indicator
    indicator = BTCSlopeProbability(
        api_key=API_KEY,
        show_4h=True,
        show_12h=True,
        show_24h=True,
        show_60h=True,
        th_buy_4=0.99,
        th_sell_4=0.01,
        th_buy_12=0.99,
        th_sell_12=0.01,
        th_buy_24=0.99,
        th_sell_24=0.01,
        th_buy_60=0.99,
        th_sell_60=0.01,
        shade_zones=True,
    )
    
    # Load data
    indicator.fetch_all()
    
    # Get latest signals
    signals = indicator.get_latest_signals()
    print("\n=== Latest Signals ===")
    for h, sig in signals.items():
        price_str = f", price=${sig['price']:.2f}" if sig.get('price') else ""
        slope_str = f", slope={sig['slope']:.2f}" if sig.get('slope') else ""
        print(f"{h}h: {sig['signal']} (prob={sig['probability']:.4f}{price_str}{slope_str}) @ {sig['timestamp']}")
    
    # Build interactive chart with all data and price
    indicator.save_plot('btc_slope_probability.html', last_n=None, show_price=True)
    
    # Show chart in browser
    indicator.show_plot(last_n=None, show_price=True)
    
    # Get combined DataFrame
    combined_df = indicator.get_combined_dataframe()
    print(f"\nCombined data: {len(combined_df)} records")
    print(combined_df.tail(10))


if __name__ == '__main__':
    main()
