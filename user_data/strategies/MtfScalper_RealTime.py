# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
import pandas as pd
from collections import deque

import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import (
	IStrategy,
	informative,
	stoploss_from_absolute,
	IntParameter,
	DecimalParameter,
)

# Import Order Flow Analysis module (with path management for hyperopt compatibility)
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from orderflow_analyzer import OrderFlowAnalyzer


def hull_moving_average(series: pd.Series, length: int) -> pd.Series:
	"""
	محاسبه Hull Moving Average (HMA)
	"""
	half_length = length // 2
	sqrt_length = int(np.sqrt(length))

	wma_half = series.rolling(window=half_length).apply(
		lambda x: np.average(x, weights=np.arange(1, half_length + 1)[-len(x):]),
		raw=True
	)

	wma_full = series.rolling(window=length).apply(
		lambda x: np.average(x, weights=np.arange(1, length + 1)[-len(x):]),
		raw=True
	)

	raw_hma = 2 * wma_half - wma_full
	hma = raw_hma.rolling(window=sqrt_length).apply(
		lambda x: np.average(x, weights=np.arange(1, sqrt_length + 1)[-len(x):]),
		raw=True
	)

	return hma


def is_rising(series: pd.Series, length: int) -> pd.Series:
	rising = pd.Series(True, index=series.index)
	for i in range(1, length + 1):
		rising = rising & (series > series.shift(i))
	return rising


def is_falling(series: pd.Series, length: int) -> pd.Series:
	falling = pd.Series(True, index=series.index)
	for i in range(1, length + 1):
		falling = falling & (series < series.shift(i))
	return falling


class KellyCriterionCalculator:
	def __init__(self,
				 lookback_trades: int = 100,
				 kelly_fraction: float = 0.25,
				 min_position_size: float = 0.01,
				 max_position_size: float = 0.05):
		self.lookback_trades = lookback_trades
		self.kelly_fraction = kelly_fraction
		self.min_position_size = min_position_size
		self.max_position_size = max_position_size
		self.recent_trades: deque = deque(maxlen=lookback_trades)

	def add_trade_result(self, profit_pct: float) -> None:
		self.recent_trades.append(profit_pct)

	def calculate_kelly_position_size(self) -> float:
		if len(self.recent_trades) < 10:
			return 0.02

		trades = list(self.recent_trades)
		wins = sum(1 for trade in trades if trade > 0)
		w = wins / len(trades)

		winning_trades = [trade for trade in trades if trade > 0]
		losing_trades = [trade for trade in trades if trade < 0]

		if not winning_trades or not losing_trades:
			return 0.02

		avg_win = np.mean(winning_trades)
		avg_loss = abs(np.mean(losing_trades))
		r = avg_win / avg_loss if avg_loss > 0 else 1.0

		kelly_percentage = w - ((1 - w) / r)
		kelly_percentage *= self.kelly_fraction

		kelly_percentage = max(self.min_position_size, kelly_percentage)
		kelly_percentage = min(self.max_position_size, kelly_percentage)

		return max(0.0, kelly_percentage)

	def get_statistics(self) -> dict:
		if len(self.recent_trades) < 1:
			return {}

		trades = list(self.recent_trades)
		wins = sum(1 for trade in trades if trade > 0)
		losses = sum(1 for trade in trades if trade < 0)

		winning_trades = [trade for trade in trades if trade > 0]
		losing_trades = [trade for trade in trades if trade < 0]

		stats = {
			'total_trades': len(trades),
			'wins': wins,
			'losses': losses,
			'win_rate': wins / len(trades) if trades else 0,
			'avg_win': np.mean(winning_trades) if winning_trades else 0,
			'avg_loss': abs(np.mean(losing_trades)) if losing_trades else 0,
			'win_loss_ratio': np.mean(winning_trades) / abs(np.mean(losing_trades)) if winning_trades and losing_trades else 1.0,
			'kelly_position': self.calculate_kelly_position_size()
		}

		return stats


class TrendDurationForecast:
	def __init__(
		self,
		smoothing_length: int = 35,
		trend_sensitivity: int = 3,
		sample_size: int = 15
	):
		self.smoothing_length = smoothing_length
		self.trend_sensitivity = trend_sensitivity
		self.sample_size = sample_size
		self.bullish_durations: deque = deque(maxlen=sample_size)
		self.bearish_durations: deque = deque(maxlen=sample_size)

	def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
		result = df.copy()
		result['hma'] = hull_moving_average(result['close'], self.smoothing_length)

		rising = is_rising(result['hma'], self.trend_sensitivity)
		falling = is_falling(result['hma'], self.trend_sensitivity)

		result['trend'] = None
		result.loc[rising, 'trend'] = True
		result.loc[falling, 'trend'] = False
		result['trend'] = result['trend'].ffill()

		self._calculate_trend_metrics(result)
		return result

	def _calculate_trend_metrics(self, df: pd.DataFrame) -> None:
		trend_count = 0
		prev_trend = None
		trend_counts = []
		bullish_avg = []
		bearish_avg = []
		trend_change = []
		probable_length = []
		exhaustion_warnings = []

		self.bullish_durations.clear()
		self.bearish_durations.clear()

		for idx, row in df.iterrows():
			current_trend = row['trend']

			if prev_trend is not None and current_trend != prev_trend:
				if prev_trend == True:
					self.bullish_durations.append(trend_count)
				elif prev_trend == False:
					self.bearish_durations.append(trend_count)

				trend_count = 0
				trend_change.append(True)
			else:
				trend_change.append(False)

			if current_trend is not None:
				trend_count += 1

			trend_counts.append(trend_count)

			bull_avg = np.mean(list(self.bullish_durations)) if self.bullish_durations else 0
			bear_avg = np.mean(list(self.bearish_durations)) if self.bearish_durations else 0

			bullish_avg.append(bull_avg)
			bearish_avg.append(bear_avg)

			if current_trend == True:
				probable_length.append(bull_avg)
			elif current_trend == False:
				probable_length.append(bear_avg)
			else:
				probable_length.append(0)

			exhaustion_warning = False
			if current_trend is not None and probable_length[-1] > 0:
				exhaustion_threshold = probable_length[-1] * 0.8
				if trend_count > exhaustion_threshold:
					exhaustion_warning = True

			exhaustion_warnings.append(exhaustion_warning)
			prev_trend = current_trend

		df['trend_count'] = trend_counts
		df['trend_change'] = trend_change
		df['bullish_avg_duration'] = bullish_avg
		df['bearish_avg_duration'] = bearish_avg
		df['probable_length'] = probable_length
		df['trend_exhaustion_warning'] = exhaustion_warnings

	def get_current_status(self, df: pd.DataFrame) -> dict:
		if df.empty:
			return {}

		last_row = df.iloc[-1]
		return {
			'current_trend': 'bullish' if last_row['trend'] == True else 'bearish' if last_row['trend'] == False else 'unknown',
			'trend_duration': int(last_row['trend_count']),
			'probable_length': round(last_row['probable_length'], 1),
			'hma_value': round(last_row['hma'], 4) if pd.notna(last_row['hma']) else None,
			'bullish_samples': list(self.bullish_durations),
			'bearish_samples': list(self.bearish_durations),
			'avg_bullish_duration': round(last_row['bullish_avg_duration'], 1),
			'avg_bearish_duration': round(last_row['bearish_avg_duration'], 1),
			'exhaustion_warning': bool(last_row.get('trend_exhaustion_warning', False)),
		}

	def should_exit_position(self, df: pd.DataFrame, position_type: str) -> tuple[bool, str]:
		if df.empty:
			return False, ""

		last_row = df.iloc[-1]
		current_trend = last_row['trend']
		trend_duration = int(last_row['trend_count'])
		probable_length = round(last_row['probable_length'], 1)
		exhaustion_warning = bool(last_row.get('trend_exhaustion_warning', False))

		if exhaustion_warning:
			if position_type == 'long' and current_trend == True:
				return True, f"Trend exhaustion warning: Duration ({trend_duration}) > 80% of average ({probable_length * 0.8:.1f})"
			elif position_type == 'short' and current_trend == False:
				return True, f"Trend exhaustion warning: Duration ({trend_duration}) > 80% of average ({probable_length * 0.8:.1f})"

		if 'trend_change' in last_row and last_row['trend_change']:
			if position_type == 'long' and current_trend == False:
				return True, "Trend reversed from bullish to bearish - exit long"
			elif position_type == 'short' and current_trend == True:
				return True, "Trend reversed from bearish to bullish - exit short"

		return False, ""

	def should_skip_entry(self, df: pd.DataFrame, position_type: str) -> tuple[bool, str]:
		if df.empty:
			return False, ""

		last_row = df.iloc[-1]
		probable_length = round(last_row['probable_length'], 1)

		min_trend_duration = 3
		if probable_length < min_trend_duration:
			return True, f"Trend too short: predicted duration ({probable_length}) < minimum ({min_trend_duration})"

		return False, ""


class RealTimeSignalAnalyzer:
	"""
	Real-time signal analyzer with false alarm filtering
	"""
	def __init__(self, min_signal_duration: int = 2):
		self.min_signal_duration = min_signal_duration
		self.signal_history = {}
		self.last_signals = {}
		self.cooldown_period = timedelta(minutes=1)

	def analyze_real_time_signals(self, dataframe: DataFrame, detail_dataframe: DataFrame, position_type: str) -> dict:
		"""
		Analyze all signals with false alarm filtering using intra-candle data
		"""
		current_time = datetime.now()

		# Get latest data
		if dataframe.empty:
			return {}

		last_row = dataframe.iloc[-1]

		signals = {
			'trend_exhaustion': False,
			'order_flow_danger': False,
			'price_pattern_reverse': False,
			'intra_candle_danger': False,
			'combined_signal': False,
			'signal_strength': 0.0,
			'exit_reason': ''
		}

		# 1. Trend Duration Analysis (Weight: 30%)
		if hasattr(self, 'trend_forecaster'):
			should_exit, exit_reason = self.trend_forecaster.should_exit_position(dataframe, position_type)
			if should_exit:
				signals['trend_exhaustion'] = True
				signals['signal_strength'] += 0.3
				signals['exit_reason'] = exit_reason

		# 2. Order Flow Analysis (Weight: 30%)
		orderflow_score = self._analyze_order_flow_signals(last_row, position_type)
		if orderflow_score > 0.3:
			signals['order_flow_danger'] = True
			signals['signal_strength'] += orderflow_score * 0.3

		# 3. Price Action Patterns (Weight: 20%)
		pattern_score = self._analyze_price_patterns(dataframe, position_type)
		if pattern_score > 0.3:
			signals['price_pattern_reverse'] = True
			signals['signal_strength'] += pattern_score * 0.2

		# 4. NEW: Intra-Candle Analysis (Weight: 20%)
		if detail_dataframe is not None and not detail_dataframe.empty:
			intra_score = self._analyze_intra_candle_signals(detail_dataframe, position_type)
			if intra_score > 0.3:
				signals['intra_candle_danger'] = True
				signals['signal_strength'] += intra_score * 0.2

		# 5. Signal Confirmation and Duration Check
		if self._is_signal_confirmed(signals, position_type, current_time):
			signals['combined_signal'] = True

		return signals

	def _analyze_order_flow_signals(self, last_row: pd.Series, position_type: str) -> float:
		"""
		Analyze order flow signals and return confidence score (0-1)
		"""
		score = 0.0

		try:
			# Check for strong order flow signals
			exhaustion_signal = int(last_row.get("exhaustion_signal", 0))
			cvd_signal = int(last_row.get("cvd_signal", 0))
			absorption_signal = int(last_row.get("absorption_signal", 0))
			imbalance_signal = int(last_row.get("imbalance_signal", 0))
			stop_hunt_signal = int(last_row.get("stop_hunt_signal", 0))

			# Calculate signal strength
			signal_strength = float(last_row.get("orderflow_signal_strength", 0))
			signal_confidence = min(1.0, abs(signal_strength))

			# Stop hunt is highest priority
			if stop_hunt_signal != 0:
				if (position_type == 'long' and stop_hunt_signal < 0) or (position_type == 'short' and stop_hunt_signal > 0):
					return 1.0  # Maximum danger

			# Strong adverse signals
			if position_type == 'long' and (exhaustion_signal < 0 or cvd_signal < 0 or absorption_signal < 0):
				score += 0.3
			elif position_type == 'short' and (exhaustion_signal > 0 or cvd_signal > 0 or absorption_signal > 0):
				score += 0.3

			# Add confidence factor
			if signal_confidence > 0.7:
				score *= 1.2  # Boost high confidence signals

			return min(score, 1.0)

		except Exception:
			return 0.0

	def _analyze_price_patterns(self, dataframe: DataFrame, position_type: str) -> float:
		"""
		Analyze price action patterns for reversal signals
		"""
		if len(dataframe) < 10:
			return 0.0

		score = 0.0
		recent_candles = dataframe.tail(10)

		try:
			# Check for reversal patterns
			if position_type == 'long':
				# Look for bearish patterns in long position
				# Shooting star/doji pattern
				if (recent_candles.iloc[-1]['close'] < recent_candles.iloc[-1]['open'] and
					recent_candles.iloc[-1]['high'] > recent_candles.iloc[-2]['high'] and
					recent_candles.iloc[-1]['low'] > recent_candles.iloc[-2]['low']):
					score += 0.4

				# Lower highs, lower lows pattern
				if (recent_candles.iloc[-1]['high'] < recent_candles.iloc[-2]['high'] and
					recent_candles.iloc[-1]['low'] < recent_candles.iloc[-2]['low']):
					score += 0.3

			elif position_type == 'short':
				# Look for bullish patterns in short position
				# Hammer/doji pattern
				if (recent_candles.iloc[-1]['close'] > recent_candles.iloc[-1]['open'] and
					recent_candles.iloc[-1]['low'] < recent_candles.iloc[-2]['low'] and
					recent_candles.iloc[-1]['high'] > recent_candles.iloc[-2]['high']):
					score += 0.4

				# Higher highs, higher lows pattern
				if (recent_candles.iloc[-1]['high'] > recent_candles.iloc[-2]['high'] and
					recent_candles.iloc[-1]['low'] > recent_candles.iloc[-2]['low']):
					score += 0.3

			# Volume confirmation
			if 'volume' in recent_candles.columns:
				avg_volume = recent_candles['volume'].rolling(5).mean().iloc[-1]
				current_volume = recent_candles.iloc[-1]['volume']
				if current_volume > avg_volume * 1.5:
					score *= 1.2  # Boost pattern with high volume

			return min(score, 1.0)

		except Exception:
			return 0.0

	def _analyze_intra_candle_signals(self, detail_dataframe: DataFrame, position_type: str) -> float:
		"""
		Analyze intra-candle signals using 1m data for early warning
		This is the key difference from TrendOptimized - real intra-candle monitoring
		"""
		if len(detail_dataframe) < 5:
			return 0.0

		score = 0.0
		recent_minutes = detail_dataframe.tail(5)  # Last 5 minutes of 1m data

		try:
			# 1. Momentum reversal in 1m timeframe
			if position_type == 'long':
				# Bearish momentum building
				price_decline = (recent_minutes['close'].iloc[-1] - recent_minutes['high'].iloc[-5]) / recent_minutes['high'].iloc[-5]
				if price_decline < -0.003:  # 0.3% decline within 5 minutes
					score += 0.3

				# Volume spike with price drop
				volume_spike = recent_minutes['volume'].iloc[-1] > recent_minutes['volume'].mean() * 1.5
				price_drop = recent_minutes['close'].iloc[-1] < recent_minutes['close'].iloc[-2]
				if volume_spike and price_drop:
					score += 0.2

				# Multiple red candles in a row
				red_candles = (recent_minutes['close'] < recent_minutes['open']).sum()
				if red_candles >= 3:
					score += 0.2

			else:  # short position
				# Bullish momentum building
				price_rise = (recent_minutes['close'].iloc[-1] - recent_minutes['low'].iloc[-5]) / recent_minutes['low'].iloc[-5]
				if price_rise > 0.003:  # 0.3% rise within 5 minutes
					score += 0.3

				# Volume spike with price rise
				volume_spike = recent_minutes['volume'].iloc[-1] > recent_minutes['volume'].mean() * 1.5
				price_rise = recent_minutes['close'].iloc[-1] > recent_minutes['close'].iloc[-2]
				if volume_spike and price_rise:
					score += 0.2

				# Multiple green candles in a row
				green_candles = (recent_minutes['close'] > recent_minutes['open']).sum()
				if green_candles >= 3:
					score += 0.2

			# 2. Support/Resistance breach in 1m data
			if position_type == 'long':
				# Breaking below recent 1m support
				recent_low = recent_minutes['low'].min()
				current_price = detail_dataframe['close'].iloc[-1]
				if current_price < recent_low * 0.998:  # 0.2% below recent low
					score += 0.3
			else:
				# Breaking above recent 1m resistance
				recent_high = recent_minutes['high'].max()
				current_price = detail_dataframe['close'].iloc[-1]
				if current_price > recent_high * 1.002:  # 0.2% above recent high
					score += 0.3

			return min(score, 1.0)

		except Exception:
			return 0.0

	def _is_signal_confirmed(self, signals: dict, position_type: str, current_time: datetime) -> bool:
		"""
		Check if signal is confirmed and not a false alarm
		"""
		# No signal at all
		if not signals.get('combined_signal', False):
			return False

		# Check cooldown period
		signal_key = f"{position_type}_exit"
		if signal_key in self.last_signals:
			time_since_last = current_time - self.last_signals[signal_key]
			if time_since_last < self.cooldown_period:
				return False  # Still in cooldown

		# Check signal strength threshold
		min_strength = 0.5  # Require at least 50% confidence
		if signals.get('signal_strength', 0) < min_strength:
			return False

		# Update last signal time
		self.last_signals[signal_key] = current_time
		return True


class MtfScalper_RealTime(IStrategy):
	"""
	Real-time monitoring strategy with enhanced exit logic
	"""
	INTERFACE_VERSION = 3

	timeframe = "5m"
	detail_timeframe = "1m"  # Enable intra-candle analysis
	process_only_new_candles = True
	startup_candle_count = 240
	can_short = True

	# Baseline risk config
	minimal_roi = {
		"0": 0.04,
		"30": 0.02,
		"60": 0.01,
	}
	stoploss = -0.10

	# Base parameters
	atr_length: int = 14
	atr_multiplier: float = 1.0
	ema_fast_len: int = 9
	ema_slow_len: int = 21
	ema_trend_len: int = 200
	adx_len: int = 14
	adx_threshold: int = 25

	# Hyperoptable parameters
	buy_rsi: IntParameter = IntParameter(low=40, high=70, default=55, space="buy", optimize=True, load=True)
	sell_rsi: IntParameter = IntParameter(low=40, high=70, default=55, space="sell", optimize=True, load=True)
	adx_thr_buy: IntParameter = IntParameter(low=20, high=35, default=25, space="buy", optimize=True, load=True)
	adx_thr_sell: IntParameter = IntParameter(low=20, high=35, default=25, space="sell", optimize=True, load=True)
	atr_threshold: IntParameter = IntParameter(low=1, high=10, default=5, space="buy", optimize=True, load=True)

	# Kelly Criterion parameters (hyperoptable)
	kelly_lookback_trades: IntParameter = IntParameter(low=50, high=200, default=100, space="buy", optimize=True, load=True)
	kelly_fraction: DecimalParameter = DecimalParameter(low=0.1, high=0.5, default=0.25, decimals=2, space="buy", optimize=True, load=True)
	kelly_min_position: DecimalParameter = DecimalParameter(low=0.005, high=0.02, default=0.01, decimals=3, space="buy", optimize=True, load=True)
	kelly_max_position: DecimalParameter = DecimalParameter(low=0.03, high=0.1, default=0.05, decimals=2, space="buy", optimize=True, load=True)

	# Trend Duration parameters (hyperoptable)
	trend_smoothing_length: IntParameter = IntParameter(low=25, high=50, default=35, space="buy", optimize=True, load=True)
	trend_sensitivity: IntParameter = IntParameter(low=2, high=4, default=3, space="buy", optimize=True, load=True)
	trend_sample_size: IntParameter = IntParameter(low=10, high=20, default=15, space="buy", optimize=True, load=True)
	min_trend_duration: IntParameter = IntParameter(low=2, high=6, default=3, space="buy", optimize=True, load=True)
	trend_exhaustion_threshold: DecimalParameter = DecimalParameter(low=0.7, high=0.9, default=0.8, decimals=2, space="buy", optimize=True, load=True)

	# Real-time monitoring parameters (hyperoptable)
	min_signal_duration: IntParameter = IntParameter(low=1, high=4, default=2, space="buy", optimize=True, load=True)
	signal_strength_threshold: DecimalParameter = DecimalParameter(low=0.3, high=0.8, default=0.5, decimals=2, space="buy", optimize=True, load=True)
	real_time_check_interval: IntParameter = IntParameter(low=30, high=180, default=60, space="buy", optimize=True, load=True)

	# Risk per trade (baseline)
	risk_per_trade: float = 0.02

	def __init__(self, config: dict) -> None:
		super().__init__(config)

		# Initialize Kelly Calculator
		self.kelly_calculator = KellyCriterionCalculator(
			lookback_trades=self.kelly_lookback_trades.value,
			kelly_fraction=float(self.kelly_fraction.value),
			min_position_size=float(self.kelly_min_position.value),
			max_position_size=float(self.kelly_max_position.value)
		)

		# Initialize Trend Duration Forecaster
		self.trend_forecaster = TrendDurationForecast(
			smoothing_length=self.trend_smoothing_length.value,
			trend_sensitivity=self.trend_sensitivity.value,
			sample_size=self.trend_sample_size.value
		)

		# Initialize Real-time Signal Analyzer
		self.signal_analyzer = RealTimeSignalAnalyzer(
			min_signal_duration=self.min_signal_duration.value
		)
		self.signal_analyzer.trend_forecaster = self.trend_forecaster

	# --- Informative higher TF indicators ---
	@informative("15m")
	def populate_indicators_15m(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=self.ema_fast_len)
		dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=self.ema_slow_len)
		dataframe["adx"] = ta.ADX(dataframe, timeperiod=self.adx_len)
		return dataframe

	@informative("1h")
	def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=self.ema_fast_len)
		dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=self.ema_slow_len)
		dataframe["adx"] = ta.ADX(dataframe, timeperiod=self.adx_len)
		return dataframe

	def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		# Base TF indicators
		dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=self.ema_fast_len)
		dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=self.ema_slow_len)
		dataframe["ema_trend"] = ta.EMA(dataframe, timeperiod=self.ema_trend_len)
		dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
		dataframe["adx"] = ta.ADX(dataframe, timeperiod=self.adx_len)

		# ATR on base TF
		dataframe["atr"] = ta.ATR(dataframe, timeperiod=self.atr_length)

		# Additional indicators
		dataframe["ma"] = ta.SMA(dataframe, timeperiod=10)
		macd_data = ta.MACD(dataframe)
		dataframe["macd"] = macd_data["macd"]
		dataframe["roc"] = ta.ROC(dataframe, timeperiod=2)
		dataframe["momentum"] = ta.MOM(dataframe, timeperiod=4)
		dataframe["bb_upper"], _, dataframe["bb_lower"] = ta.BBANDS(dataframe, timeperiod=20)
		dataframe["cci"] = ta.CCI(dataframe, timeperiod=20)
		dataframe["stoch"] = ta.STOCH(dataframe)["slowk"]
		dataframe["obv"] = ta.OBV(dataframe)

		# Normalization (z-score)
		numeric_cols = ["rsi", "atr", "ma", "macd", "roc", "momentum", "bb_upper", "cci", "stoch", "obv"]
		for col in numeric_cols:
			if col in dataframe.columns and dataframe[col].dtype in ['float64', 'int64']:
				dataframe[f"normalized_{col}"] = (dataframe[col] - dataframe[col].rolling(14).mean()) / dataframe[col].rolling(14).std()

		# Dynamic Weighting
		trend_strength = abs(dataframe["ema_fast"] - dataframe["close"])
		strong_trend = trend_strength > trend_strength.rolling(14).mean() + 1.5 * trend_strength.rolling(14).std()
		dataframe["w_momentum"] = strong_trend.astype(int) * 1.5 + 1.0

		# Regime Filter R (Bollinger)
		dataframe["R"] = 0
		if dataframe["bb_upper"].dtype in ['float64', 'int64'] and dataframe["ma"].dtype in ['float64', 'int64']:
			dataframe.loc[(dataframe["close"] > dataframe["bb_upper"]) & (dataframe["close"] > dataframe["ma"]), "R"] = 1
			dataframe.loc[(dataframe["close"] < dataframe["bb_lower"]) & (dataframe["close"] < dataframe["ma"]), "R"] = -1

		# Volatility V
		dataframe["V"] = 1 / dataframe["atr"]

		# Aggregate Score S
		dataframe["S"] = dataframe["normalized_rsi"] * dataframe["w_momentum"]

		# Target T
		dataframe["&-target"] = dataframe["S"] * dataframe["R"] * dataframe["V"]

		# Momentum-Strength filter
		dataframe["momentum_strength"] = abs(dataframe["close"].pct_change(20)) / dataframe["atr"]

		# --- Feature Engineering ---
		for lag in [1, 3, 5, 10]:
			dataframe[f'return_lag_{lag}'] = dataframe['close'].pct_change(lag)

		for w in [30, 60, 120]:
			dataframe[f'vol_{w}'] = dataframe['close'].pct_change().rolling(w).std()

		dataframe['vol_change_1'] = dataframe['volume'].pct_change(1)
		for w in [30, 60]:
			dataframe[f'vol_mean_{w}'] = dataframe['volume'].rolling(w).mean()
			dataframe[f'vol_over_mean_{w}'] = dataframe['volume'] / (dataframe[f'vol_mean_{w}'] + 1e-9)

		dataframe['ema_10'] = ta.EMA(dataframe, timeperiod=10)
		dataframe['ema_30'] = ta.EMA(dataframe, timeperiod=30)
		dataframe['ema_diff_10_30'] = dataframe['ema_10'] - dataframe['ema_30']

		dataframe['hl_spread'] = (dataframe['high'] - dataframe['low']) / ((dataframe['high'] + dataframe['low']) / 2 + 1e-9)

		# --- Advanced Features ---
		for lag in [3, 5]:
			dataframe[f'rsi_lag_{lag}'] = dataframe['rsi'].shift(lag)

		macd, macdsignal, macdhist = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
		dataframe['macd_hist'] = macdhist

		dataframe['hl_spread_mean_30'] = dataframe['hl_spread'].rolling(30).mean()
		dataframe['hl_spread_over_mean'] = dataframe['hl_spread'] / (dataframe['hl_spread_mean_30'] + 1e-9)

		# Fillna
		dataframe.fillna(0, inplace=True)

		# --- TREND DURATION FORECAST INTEGRATION ---
		dataframe = self.trend_forecaster.calculate(dataframe)

		# Update exhaustion threshold
		exhaustion_threshold = float(self.trend_exhaustion_threshold.value)
		dataframe['trend_exhaustion_warning'] = (
			dataframe['trend_count'] > (dataframe['probable_length'] * exhaustion_threshold)
		) & (dataframe['probable_length'] > 0)

		# --- Order Flow Analysis Integration ---
		if not hasattr(self, 'orderflow_analyzer'):
			self.orderflow_analyzer = OrderFlowAnalyzer(timeframe=self.timeframe)

		orderbook = None
		try:
			if hasattr(self.dp, 'orderbook'):
				orderbook = self.dp.orderbook(metadata['pair'], 20)
		except:
			pass

		dataframe = self.orderflow_analyzer.generate_all_signals(
			dataframe,
			orderbook=orderbook
		)

		return dataframe

	def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		dataframe["enter_long"] = 0
		dataframe["enter_short"] = 0

		# --- TREND DURATION FILTER ---
		skip_long, skip_long_reason = self.trend_forecaster.should_skip_entry(dataframe, 'long')
		skip_short, skip_short_reason = self.trend_forecaster.should_skip_entry(dataframe, 'short')

		# --- TREND CONDITIONS ---
		main_trend_up = (dataframe["ema_fast"] > dataframe["ema_slow"]) & (dataframe["close"] > dataframe["ema_trend"])
		main_trend_down = (dataframe["ema_fast"] < dataframe["ema_slow"]) & (dataframe["close"] < dataframe["ema_trend"])
		main_strong_trend_buy = dataframe["adx"] > float(self.adx_thr_buy.value)
		main_strong_trend_sell = dataframe["adx"] > float(self.adx_thr_sell.value)

		confirm_trend_up = dataframe["ema_fast_15m"] > dataframe["ema_slow_15m"]
		confirm_trend_down = dataframe["ema_fast_15m"] < dataframe["ema_slow_15m"]
		confirm_strong_trend_buy = dataframe["adx_15m"] > float(self.adx_thr_buy.value)
		confirm_strong_trend_sell = dataframe["adx_15m"] > float(self.adx_thr_sell.value)

		filter_trend_up = dataframe["ema_fast_1h"] > dataframe["ema_slow_1h"]
		filter_trend_down = dataframe["ema_fast_1h"] < dataframe["ema_slow_1h"]
		filter_strong_trend_buy = dataframe["adx_1h"] > float(self.adx_thr_buy.value)
		filter_strong_trend_sell = dataframe["adx_1h"] > float(self.adx_thr_sell.value)

		aligned_bullish = main_trend_up & confirm_trend_up & filter_trend_up
		aligned_bearish = main_trend_down & confirm_trend_down & filter_trend_down

		# Volatility filter
		atr_pct = (dataframe["atr"] / dataframe["close"]) * 100
		volatility_filter = atr_pct < float(self.atr_threshold.value)

		# --- ENTRY CONDITIONS ---
		buy_cond = (
			aligned_bullish
			& main_strong_trend_buy
			& confirm_strong_trend_buy
			& filter_strong_trend_buy
			& (dataframe["rsi"] > float(self.buy_rsi.value))
			& (dataframe["close"] > dataframe["open"])
			& volatility_filter
			& (~skip_long)
		)

		sell_cond = (
			aligned_bearish
			& main_strong_trend_sell
			& confirm_strong_trend_sell
			& filter_strong_trend_sell
			& (dataframe["rsi"] < float(self.sell_rsi.value))
			& (dataframe["close"] < dataframe["open"])
			& volatility_filter
			& (~skip_short)
		)

		dataframe.loc[buy_cond, "enter_long"] = 1
		dataframe.loc[sell_cond, "enter_short"] = 1

		return dataframe

	def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		# Use custom_stoploss for real-time exits
		dataframe["exit_long"] = 0
		dataframe["exit_short"] = 0
		return dataframe

	# --- Protections ---
	@property
	def protections(self):
		return [
			{
				"method": "CooldownPeriod",
				"stop_duration_candles": 2,
			},
			{
				"method": "MaxDrawdown",
				"lookback_period_candles": 48,
				"trade_limit": 20,
				"stop_duration_candles": 12,
				"max_allowed_drawdown": 0.1,
			},
			{
				"method": "StoplossGuard",
				"lookback_period_candles": 24,
				"trade_limit": 4,
				"stop_duration_candles": 4,
				"only_per_pair": False,
				"only_per_side": False,
			},
			{
				"method": "LowProfitPairs",
				"lookback_period_candles": 6,
				"trade_limit": 2,
				"stop_duration_candles": 2,
				"required_profit": 0.02,
			},
		]

	# --- REAL-TIME MONITORING EXIT STRATEGY ---
	def custom_stoploss(
		self,
		pair: str,
		trade,
		current_time: datetime,
		current_rate: float,
		current_profit: float,
		**kwargs,
	) -> float:
		"""
		Real-time monitoring with false alarm filtering
		"""
		if trade is None or trade.open_date_utc is None:
			return self.stoploss

		try:
			# Get latest analyzed dataframe
			dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
			if dataframe is None or dataframe.empty:
				return self.stoploss
			atr_val = float(dataframe.iloc[-1].get("atr", 0.0))
			if atr_val <= 0:
				return self.stoploss

			# --- REAL-TIME SIGNAL ANALYSIS ---
			position_type = 'long' if trade.is_long else 'short'

			# Get detail dataframe for intra-candle analysis
			detail_dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.detail_timeframe)

			real_time_signals = self.signal_analyzer.analyze_real_time_signals(
				dataframe, detail_dataframe, position_type
			)

			# Exit on confirmed strong signal
			if real_time_signals.get('combined_signal', False):
				self.kelly_calculator.add_trade_result(current_profit)
				return 0.0  # Exit immediately

			# --- SAFETY MECHANISMS ---
			# Time-Stop: Use trend-aware timeout
			open_time = trade.open_date_utc
			elapsed_bars = int((current_time - open_time).total_seconds() / (5 * 60))

			trend_status = self.trend_forecaster.get_current_status(dataframe)
			avg_duration = trend_status.get('avg_bullish_duration' if trade.is_long else 'avg_bearish_duration', 12)
			trend_timeout = max(15, int(avg_duration * 1.2))

			if elapsed_bars >= trend_timeout:
				self.kelly_calculator.add_trade_result(current_profit)
				return 0.0

			# Dynamic stoploss: Move to breakeven + profit protection
			if current_profit > 0.015:
				breakeven_plus = 0.008
				return float(breakeven_plus)

			# Standard ATR-based stop
			stop_distance = self.atr_multiplier * atr_val
			move_pct = stop_distance / current_rate
			return float(-move_pct)

		except Exception:
			return self.stoploss

	# --- KELLY CRITERION POSITION SIZING ---
	def custom_stake_amount(
		self,
		pair: str,
		current_time: datetime,
		current_rate: float,
		proposed_stake: float,
		min_stake: float | None,
		max_stake: float,
		leverage: float,
		entry_tag: str | None,
		side: str,
		**kwargs,
	) -> float:
		try:
			kelly_position_size = self.kelly_calculator.calculate_kelly_position_size()
			available_equity = self.wallets.get_total_stake_amount()
			kelly_stake = kelly_position_size * available_equity

			if min_stake is not None:
				kelly_stake = max(kelly_stake, float(min_stake))
			kelly_stake = min(kelly_stake, float(max_stake))

			return float(min(kelly_stake, proposed_stake * 2.5))

		except Exception:
			return proposed_stake

	# --- Trade completion callback for Kelly learning ---
	def custom_exit(
		self,
		pair: str,
		trade: 'Trade',
		current_time: datetime,
		current_rate: float,
		current_profit: float,
		**kwargs,
	) -> Optional[str]:
		self.kelly_calculator.add_trade_result(current_profit)

		if len(self.kelly_calculator.recent_trades) % 25 == 0:
			stats = self.kelly_calculator.get_statistics()
			self.dp.send_msg(f"Real-time Kelly Update: Win Rate={stats.get('win_rate', 0):.2%}, "
							f"Win/Loss Ratio={stats.get('win_loss_ratio', 0):.2f}, "
							f"Kelly Position={stats.get('kelly_position', 0):.2%}")

		return None

	# --- Futures: leverage callback ---
	def leverage(
		self,
		pair: str,
		current_time: datetime,
		current_rate: float,
		proposed_leverage: float,
		max_leverage: float,
		entry_tag: Optional[str],
		side: str,
		**kwargs,
	) -> float:
		return float(min(3.0, max_leverage))