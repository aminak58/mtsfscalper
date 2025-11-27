# OrderFlowAnalyzer - Advanced Order Flow Analysis for FreqTrade
# ============================================================
# This module provides sophisticated order flow analysis capabilities
# without requiring tick-level data, using volume-weighted analysis
# and market microstructure pattern recognition.

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from datetime import datetime, timedelta
import talib.abstract as ta


class OrderFlowAnalyzer:
    """
    Advanced Order Flow Analysis module for detecting market microstructure patterns
    without tick data. Uses volume-weighted analysis and market microstructure
    pattern recognition to provide early exit signals.
    """

    def __init__(self, timeframe: str = "5m", depth_levels: int = 10):
        self.timeframe = timeframe
        self.depth_levels = depth_levels
        self.epsilon = 1e-9  # Prevent division by zero

        # Signal confidence thresholds (conservative defaults)
        self.exhaustion_threshold = 0.7
        self.absorption_threshold = 0.65
        self.divergence_threshold = 0.6

    def detect_exhaustion(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect buying/selling exhaustion patterns using volume climax
        and momentum decay analysis.
        """
        # Calculate volume indicators with LOWERED thresholds
        volume_mean = df['volume'].rolling(window=20).mean()
        volume_std = df['volume'].rolling(window=20).std()
        volume_spike = (df['volume'] - volume_mean) / volume_std

        # Calculate ATR for normalized price movement
        atr = ta.ATR(df, timeperiod=14)

        # Price momentum indicators
        rsi = ta.RSI(df, timeperiod=14)
        momentum = (df['close'] - df['close'].shift(10)) / df['close'].shift(10)

        # Volume-weighted price change
        price_change_volume = (df['close'] - df['open']) * df['volume'] / (df['high'] - df['low'] + self.epsilon)
        price_change_volume_norm = price_change_volume / price_change_volume.rolling(20).std()

        # RELAXED Climax detection: Lower thresholds for more signals
        volume_climax = (
            (volume_spike > 1.2) &                           # Volume spike > 1.2 standard deviations (was 2.0)
            (abs(df['close'] - df['open']) > atr * 0.4) &    # Large price movement (was 0.6)
            (abs(price_change_volume_norm) > 0.8)            # Volume-weighted momentum (was 1.5)
        )

        # RELAXED Exhaustion patterns - lower thresholds for more signals
        exhaustion_buy = (
            volume_climax &
            (rsi > 65) &                                    # Overbought (was 70)
            (momentum > 0.01) &                             # Moderate upward momentum (was 0.02)
            (df['close'] > df['close'].rolling(5).mean())   # Above short-term MA
        )

        exhaustion_sell = (
            volume_climax &
            (rsi < 35) &                                    # Oversold (was 30)
            (momentum < -0.01) &                            # Moderate downward momentum (was -0.02)
            (df['close'] < df['close'].rolling(5).mean())   # Below short-term MA
        )

        df['exhaustion_buy'] = exhaustion_buy.astype(int)
        df['exhaustion_sell'] = exhaustion_sell.astype(int)
        df['exhaustion_signal'] = np.where(exhaustion_buy, 1, np.where(exhaustion_sell, -1, 0))

        return df

    def detect_cvd_divergence(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Approximate Cumulative Volume Delta (CVD) and detect divergences
        with price action using OHLCV data.
        """
        # Simulate buying/selling pressure from price action and volume
        # This is an approximation of real CVD from tick data

        # ADVANCED Volume Analysis with VWAP and Profiling

        # Volume-weighted price movement
        price_position = (df['close'] - df['low']) / (df['high'] - df['low'] + self.epsilon)

        # Intraday movement strength
        intraday_range = df['high'] - df['low']
        close_position = (df['close'] - df['open']) / (intraday_range + self.epsilon)

        # Calculate VWAP (Volume Weighted Average Price)
        typical_price = (df['high'] + df['low'] + df['close'] + df['open']) / 4
        cumulative_volume = df['volume'].cumsum()
        cumulative_price_volume = (typical_price * df['volume']).cumsum()
        vwap = cumulative_price_volume / cumulative_volume

        # VWAP positioning for trend context
        vwap_position = (df['close'] - vwap) / (vwap + self.epsilon)

        # Enhanced buying/selling pressure with VWAP context
        buying_pressure = price_position * df['volume'] * (1 + close_position)
        selling_pressure = (1 - price_position) * df['volume'] * (1 - close_position)

        # Calculate approximate CVD
        delta_approx = buying_pressure - selling_pressure
        cvd_approx = delta_approx.rolling(window=20).sum()

        # Normalize CVD for better signal detection
        cvd_norm = cvd_approx / cvd_approx.rolling(50).std()

        # Add VWAP-based signals
        df['vwap'] = vwap
        df['vwap_position'] = vwap_position

        # Detect divergences
        price_highs = df['close'] > df['close'].rolling(10).max()
        price_lows = df['close'] < df['close'].rolling(10).min()

        cvd_highs = cvd_norm > cvd_norm.rolling(10).max()
        cvd_lows = cvd_norm < cvd_norm.rolling(10).min()

        # ENHANCED divergence detection with VWAP context
        # Bullish divergence: Price making new lows but CVD not + above VWAP support
        bullish_divergence = (
            price_lows &
            (cvd_norm > cvd_norm.rolling(20).quantile(0.4)) &  # Was 0.3, relaxed
            (vwap_position > -0.01)  # Price above VWAP shows underlying strength
        )

        # Bearish divergence: Price making new highs but CVD not + below VWAP weakness
        bearish_divergence = (
            price_highs &
            (cvd_norm < cvd_norm.rolling(20).quantile(0.6)) &  # Was 0.7, relaxed
            (vwap_position < 0.01)   # Price below VWAP shows underlying weakness
        )

        df['cvd_approx'] = cvd_approx
        df['cvd_norm'] = cvd_norm
        df['bullish_divergence'] = bullish_divergence.astype(int)
        df['bearish_divergence'] = bearish_divergence.astype(int)
        df['cvd_signal'] = np.where(bullish_divergence, 1, np.where(bearish_divergence, -1, 0))

        return df

    def detect_absorption(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect absorption patterns where high volume occurs with
        minimal price movement, indicating smart money accumulation.
        """
        # Calculate volatility and range metrics
        atr = ta.ATR(df, timeperiod=14)
        intraday_range = df['high'] - df['low']
        range_ratio = intraday_range / (atr + self.epsilon)

        # Volume metrics
        volume_mean = df['volume'].rolling(window=20).mean()
        volume_ratio = df['volume'] / volume_mean

        # Price action context
        prev_trend_up = df['close'] > df['close'].rolling(10).mean()
        prev_trend_down = df['close'] < df['close'].rolling(10).mean()

        # RELAXED Absorption patterns - lower thresholds for more signals
        # High volume + small price range + directional bias = absorption
        absorption_buy = (
            (volume_ratio > 1.5) &                    # High volume (was 1.8)
            (range_ratio < 0.6) &                     # Small price range (was 0.4)
            (df['close'] > df['open']) &              # Bullish close
            prev_trend_down                           # After downtrend
        )

        absorption_sell = (
            (volume_ratio > 1.5) &                    # High volume (was 1.8)
            (range_ratio < 0.6) &                     # Small price range (was 0.4)
            (df['close'] < df['open']) &              # Bearish close
            prev_trend_up                             # After uptrend
        )

        # Additional absorption confirmation
        # Close near the high/low despite range being small
        close_position_high = (df['close'] - df['low']) / (intraday_range + self.epsilon) > 0.7
        close_position_low = (df['high'] - df['close']) / (intraday_range + self.epsilon) > 0.7

        absorption_buy_strong = absorption_buy & close_position_high
        absorption_sell_strong = absorption_sell & close_position_low

        df['absorption_buy'] = absorption_buy.astype(int)
        df['absorption_sell'] = absorption_sell.astype(int)
        df['absorption_buy_strong'] = absorption_buy_strong.astype(int)
        df['absorption_sell_strong'] = absorption_sell_strong.astype(int)
        df['absorption_signal'] = np.where(absorption_buy_strong, 1,
                                          np.where(absorption_sell_strong, -1, 0))

        return df

    def detect_imbalance(self, df: pd.DataFrame, orderbook: Optional[Dict] = None) -> pd.DataFrame:
        """
        Detect market imbalance and pressure using volume flow
        analysis and available orderbook data.
        """
        # Volume pressure analysis
        volume_pressure = (df['close'] - df['open']) * df['volume'] / (df['high'] - df['low'] + self.epsilon)
        volume_pressure_norm = volume_pressure / volume_pressure.rolling(20).std()

        # Multi-timeframe alignment
        short_term_ma = df['close'].rolling(5).mean()
        medium_term_ma = df['close'].rolling(20).mean()
        long_term_ma = df['close'].rolling(50).mean()

        trend_alignment_up = (short_term_ma > medium_term_ma) & (medium_term_ma > long_term_ma)
        trend_alignment_down = (short_term_ma < medium_term_ma) & (medium_term_ma < long_term_ma)

        # RELAXED Strong imbalance conditions - lower thresholds
        strong_buy_pressure = (
            (volume_pressure_norm > 0.8) &              # Moderate volume pressure (was 1.5)
            (df['close'] > short_term_ma) &             # Above short MA
            trend_alignment_up                          # Trend aligned
        )

        strong_sell_pressure = (
            (volume_pressure_norm < -0.8) &            # Moderate volume pressure (was -1.5)
            (df['close'] < short_term_ma) &            # Below short MA
            trend_alignment_down                        # Trend aligned
        )

        # Orderbook imbalance if available
        if orderbook:
            bid_ask_imbalance = self._calculate_orderbook_imbalance(orderbook)
            df['orderbook_imbalance'] = bid_ask_imbalance

            # Combine with volume pressure
            strong_buy_pressure = strong_buy_pressure & (bid_ask_imbalance > 0.3)
            strong_sell_pressure = strong_sell_pressure & (bid_ask_imbalance < -0.3)
        else:
            df['orderbook_imbalance'] = 0

        df['volume_pressure'] = volume_pressure_norm
        df['strong_buy_pressure'] = strong_buy_pressure.astype(int)
        df['strong_sell_pressure'] = strong_sell_pressure.astype(int)
        df['imbalance_signal'] = np.where(strong_buy_pressure, 1,
                                         np.where(strong_sell_pressure, -1, 0))

        return df

    def detect_pressure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ADAPTIVE pressure detection using volatility-adjusted thresholds
        and multi-timeframe confirmation.
        """
        # Calculate ATR for volatility normalization
        atr = ta.ATR(df, timeperiod=14)
        atr_pct = (atr / df['close']) * 100  # ATR as percentage

        # Calculate pressure components
        price_momentum = (df['close'] - df['close'].shift(5)) / df['close'].shift(5)
        volume_change = df['volume'].pct_change()
        spread_pressure = (df['high'] - df['low']) / df['close']  # Volatility indicator

        # Normalize components
        price_momentum_norm = price_momentum / price_momentum.rolling(20).std()
        volume_change_norm = volume_change / volume_change.rolling(20).std()
        spread_pressure_norm = spread_pressure / spread_pressure.rolling(20).std()

        # VOLATILITY-ADJUSTED thresholds
        # In high volatility markets, expect larger movements
        volatility_multiplier = np.where(atr_pct > 2.0, 1.5, np.where(atr_pct > 1.0, 1.25, 1.0))

        # Aggregate pressure score
        pressure_score = (
            price_momentum_norm * 0.4 +          # 40% weight to price momentum
            volume_change_norm * 0.3 +           # 30% weight to volume change
            spread_pressure_norm * 0.3           # 30% weight to volatility
        )

        # ADAPTIVE pressure extremes based on volatility
        adaptive_buy_threshold = 1.5 / volatility_multiplier
        adaptive_sell_threshold = -1.5 / volatility_multiplier

        extreme_buy_pressure = pressure_score > adaptive_buy_threshold
        extreme_sell_pressure = pressure_score < adaptive_sell_threshold

        # Multi-timeframe confirmation (if we have higher timeframe data)
        # This makes signals more reliable
        tf_trend_strength = abs(df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).mean()
        trend_confirm = tf_trend_strength > 0.02  # 2% trend minimum

        # Final pressure signals with trend confirmation
        final_buy_pressure = extreme_buy_pressure & trend_confirm
        final_sell_pressure = extreme_sell_pressure & trend_confirm

        df['pressure_score'] = pressure_score
        df['adaptive_buy_threshold'] = adaptive_buy_threshold
        df['adaptive_sell_threshold'] = adaptive_sell_threshold
        df['extreme_buy_pressure'] = extreme_buy_pressure.astype(int)
        df['extreme_sell_pressure'] = extreme_sell_pressure.astype(int)
        df['pressure_signal'] = np.where(final_buy_pressure, 1,
                                        np.where(final_sell_pressure, -1, 0))

        return df

    def generate_early_exit_signals(self, df: pd.DataFrame, current_profit: float = 0.0) -> pd.DataFrame:
        """
        Generate early exit signals based on comprehensive order flow analysis.
        """
        # Calculate signal confidence
        signal_strength = 0

        # Increased weakness detection weights for faster exit signals
        # Exhaustion signals (highest weight - increased for early exit)
        signal_strength += df['exhaustion_signal'] * 0.35  # Increased from 0.3

        # Divergence signals (increased for early weakness detection)
        signal_strength += df['cvd_signal'] * 0.30  # Increased from 0.25

        # Absorption signals (contrarian - early exit)
        signal_strength += df['absorption_signal'] * 0.30  # Increased from 0.25

        # Imbalance signals (increased for early pressure detection)
        signal_strength += df['imbalance_signal'] * 0.25  # Increased from 0.20

        # Pressure signals (increased for early volatility detection)
        signal_strength += df['pressure_signal'] * 0.20  # Increased from 0.15

        # VWAP trend signals (new)
        vwap_trend_signal = np.where(
            (df['vwap_position'] > 0.005) & (df['vwap_position'] > df['vwap_position'].rolling(5).mean()),
            1,  # Strong VWAP uptrend support
            np.where(
                (df['vwap_position'] < -0.005) & (df['vwap_position'] < df['vwap_position'].rolling(5).mean()),
                -1,  # Strong VWAP downtrend resistance
                0
            )
        )
        signal_strength += vwap_trend_signal * 0.1
        df['vwap_trend_signal'] = vwap_trend_signal

        # Stop Hunt detection signals (highest priority - immediate exit)
        if 'stop_hunt_signal' in df.columns:
            signal_strength += df['stop_hunt_signal'] * 0.4  # High weight for stop hunts

        # Early exit conditions for profitable positions
        # This is calculated per trade in custom_stoploss, not here
        exit_on_exhaustion = pd.Series([0] * len(df), index=df.index)

        df['orderflow_signal_strength'] = signal_strength
        df['early_exit_signal'] = exit_on_exhaustion

        return df

    def _calculate_orderbook_imbalance(self, orderbook: Dict) -> float:
        """Calculate orderbook imbalance if data is available."""
        try:
            bids = orderbook.get('bids', [])
            asks = orderbook.get('asks', [])

            if not bids or not asks:
                return 0.0

            # Calculate total volume at best levels
            bid_volume = sum(float(bid[1]) for bid in bids[:self.depth_levels])
            ask_volume = sum(float(ask[1]) for ask in asks[:self.depth_levels])

            # Return imbalance ratio
            if bid_volume + ask_volume == 0:
                return 0.0

            return (bid_volume - ask_volume) / (bid_volume + ask_volume)

        except Exception:
            return 0.0

    def detect_stop_hunt(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect stop hunt patterns where price manipulatively breaches key levels
        with high volume followed by quick reversal - indicating false breakout.
        """
        # Calculate key levels and volatility
        atr = ta.ATR(df, timeperiod=14)
        high_20 = df['high'].rolling(20).max()
        low_20 = df['low'].rolling(20).min()
        high_10 = df['high'].rolling(10).max()
        low_10 = df['low'].rolling(10).min()

        # Volume metrics for spike detection
        volume_mean = df['volume'].rolling(window=20).mean()
        volume_spike = df['volume'] / volume_mean

        # Price movement metrics
        price_change = (df['close'] - df['open']) / df['open']
        intraday_range = (df['high'] - df['low']) / df['close']

        # Detect key level breaches
        # 1. Price breaches recent high/low with high volume
        high_breach = (df['high'] > high_20.shift(1)) & (volume_spike > 1.5)
        low_breach = (df['low'] < low_20.shift(1)) & (volume_spike > 1.5)

        # 2. Strong directional move through key level
        strong_up_move = (price_change > atr * 0.8 / df['close']) & (df['close'] > high_10.shift(1))
        strong_down_move = (price_change < -atr * 0.8 / df['close']) & (df['close'] < low_10.shift(1))

        # 3. Check for immediate reversal after breach (stop hunt confirmation)
        # Look ahead 1-3 bars for reversal
        reversal_up = (
            (df['low'] < low_20.shift(1)) &  # Breached low
            (df['close'] > df['open']) &     # Bullish close
            (volume_spike > 1.8)             # High volume on breach
        )

        reversal_down = (
            (df['high'] > high_20.shift(1)) &  # Breached high
            (df['close'] < df['open']) &        # Bearish close
            (volume_spike > 1.8)               # High volume on breach
        )

        # 4. Failed follow-through - price quickly reverses after breach
        # This indicates the breach was manipulative
        next_bar_reversal_up = (
            reversal_up &
            (df['close'].shift(-1) > df['close'] * 1.002)  # Next bar continues upward
        )

        next_bar_reversal_down = (
            reversal_down &
            (df['close'].shift(-1) < df['close'] * 0.998)  # Next bar continues downward
        )

        # 5. Volume spike during breach followed by exhaustion
        volume_exhaustion_up = (
            (volume_spike > 2.0) &           # Massive volume spike
            (price_change > 0) &             # Up move
            (df['close'] < df['high'] * 0.99)  # Failed to hold highs
        )

        volume_exhaustion_down = (
            (volume_spike > 2.0) &           # Massive volume spike
            (price_change < 0) &             # Down move
            (df['close'] > df['low'] * 1.01)  # Failed to hold lows
        )

        # Combine stop hunt signals
        stop_hunt_buy = (
            (reversal_up | next_bar_reversal_up | volume_exhaustion_up) &
            (intraday_range > atr / df['close'] * 0.5)  # High volatility
        )

        stop_hunt_sell = (
            (reversal_down | next_bar_reversal_down | volume_exhaustion_down) &
            (intraday_range > atr / df['close'] * 0.5)  # High volatility
        )

        # Store signals
        df['stop_hunt_buy'] = stop_hunt_buy.astype(int)
        df['stop_hunt_sell'] = stop_hunt_sell.astype(int)
        df['stop_hunt_signal'] = np.where(stop_hunt_buy, 1,
                                         np.where(stop_hunt_sell, -1, 0))

        return df

    def generate_all_signals(self, df: pd.DataFrame, orderbook: Optional[Dict] = None,
                           current_profit: float = 0.0) -> pd.DataFrame:
        """
        Generate all order flow signals in a single call.
        """
        # Apply all detection methods
        df = self.detect_exhaustion(df)
        df = self.detect_cvd_divergence(df)
        df = self.detect_absorption(df)
        df = self.detect_imbalance(df, orderbook)
        df = self.detect_pressure(df)
        df = self.detect_stop_hunt(df)  # New stop hunt detection
        df = self.generate_early_exit_signals(df, current_profit)

        return df


# Utility functions for mock data generation and testing
class OrderFlowMockDataGenerator:
    """
    Generate realistic mock data with order flow patterns for testing.
    """

    def __init__(self, base_price: float = 50000.0):
        self.base_price = base_price

    def generate_exhaustion_pattern(self, length: int = 100) -> pd.DataFrame:
        """Generate OHLCV data with exhaustion patterns."""
        # Create base trending data
        np.random.seed(42)
        dates = pd.date_range(start='2024-01-01', periods=length, freq='5min')

        # Simulate trending price with exhaustion
        trend = np.linspace(0, 0.05, length)  # 5% uptrend
        noise = np.random.normal(0, 0.001, length)
        price = self.base_price * (1 + trend + noise)

        # Generate OHLCV
        df = pd.DataFrame({
            'date': dates,
            'open': price,
            'high': price * (1 + np.random.uniform(0.001, 0.01, length)),
            'low': price * (1 - np.random.uniform(0.001, 0.01, length)),
            'close': price,
            'volume': np.random.exponential(1000000, length)
        })

        # Add exhaustion zone (high volume, climax)
        exhaustion_start = int(length * 0.7)
        df.loc[exhaustion_start:, 'volume'] *= 3  # Volume spike
        df.loc[exhaustion_start:, 'high'] *= 1.02  # Larger ranges
        df.loc[exhaustion_start:, 'low'] *= 0.98

        return df

    def generate_absorption_pattern(self, length: int = 50) -> pd.DataFrame:
        """Generate OHLCV data with absorption patterns."""
        np.random.seed(123)
        dates = pd.date_range(start='2024-01-01', periods=length, freq='5min')

        # Sideways market with absorption
        price = np.full(length, self.base_price)
        price += np.random.normal(0, self.base_price * 0.001, length)

        df = pd.DataFrame({
            'date': dates,
            'open': price,
            'high': price * (1 + np.random.uniform(0.0001, 0.002, length)),
            'low': price * (1 - np.random.uniform(0.0001, 0.002, length)),
            'close': price,
            'volume': np.random.exponential(800000, length)
        })

        # Absorption zone: high volume, small range
        absorption_start = int(length * 0.4)
        df.loc[absorption_start:absorption_start+10, 'volume'] *= 2.5
        df.loc[absorption_start:absorption_start+10, 'high'] = price[absorption_start] * 1.001
        df.loc[absorption_start:absorption_start+10, 'low'] = price[absorption_start] * 0.999

        return df