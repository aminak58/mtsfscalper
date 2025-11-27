# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
from datetime import datetime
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

# Import Order Flow Analysis module
from orderflow_analyzer import OrderFlowAnalyzer


def hull_moving_average(series: pd.Series, length: int) -> pd.Series:
	"""
	محاسبه Hull Moving Average (HMA)
	فرمول: HMA = WMA(2 * WMA(n/2) - WMA(n), sqrt(n))
	"""
	half_length = length // 2
	sqrt_length = int(np.sqrt(length))

	# WMA با طول n/2
	wma_half = series.rolling(window=half_length).apply(
		lambda x: np.average(x, weights=np.arange(1, half_length + 1)[-len(x):]),
		raw=True
	)

	# WMA با طول n
	wma_full = series.rolling(window=length).apply(
		lambda x: np.average(x, weights=np.arange(1, length + 1)[-len(x):]),
		raw=True
	)

	# محاسبه نهایی HMA
	raw_hma = 2 * wma_half - wma_full
	hma = raw_hma.rolling(window=sqrt_length).apply(
		lambda x: np.average(x, weights=np.arange(1, sqrt_length + 1)[-len(x):]),
		raw=True
	)

	return hma


def is_rising(series: pd.Series, length: int) -> pd.Series:
	"""
	بررسی صعودی بودن سری به مدت length کندل متوالی
	"""
	rising = pd.Series(True, index=series.index)
	for i in range(1, length + 1):
		rising = rising & (series > series.shift(i))
	return rising


def is_falling(series: pd.Series, length: int) -> pd.Series:
	"""
	بررسی نزولی بودن سری به مدت length کندل متوالی
	"""
	falling = pd.Series(True, index=series.index)
	for i in range(1, length + 1):
		falling = falling & (series < series.shift(i))
	return falling


class KellyCriterionCalculator:
	"""
	Kelly Criterion position sizing for trading
	Formula: Kelly% = W - [(1-W)/R]
	where W = win rate, R = win/loss ratio
	"""

	def __init__(self,
				 lookback_trades: int = 100,
				 kelly_fraction: float = 0.25,
				 min_position_size: float = 0.01,
				 max_position_size: float = 0.05):
		"""
		Parameters:
		-----------
		lookback_trades : int
			Number of recent trades to calculate Kelly from (default: 100)
		kelly_fraction : float
			Fraction of full Kelly to use for safety (default: 0.25 = 25% Kelly)
		min_position_size : float
			Minimum position size as fraction of equity (default: 1%)
		max_position_size : float
			Maximum position size as fraction of equity (default: 5%)
		"""
		self.lookback_trades = lookback_trades
		self.kelly_fraction = kelly_fraction
		self.min_position_size = min_position_size
		self.max_position_size = max_position_size

		# Store recent trade results for Kelly calculation
		self.recent_trades: deque = deque(maxlen=lookback_trades)

	def add_trade_result(self, profit_pct: float) -> None:
		"""Add a completed trade result to the history"""
		self.recent_trades.append(profit_pct)

	def calculate_kelly_position_size(self) -> float:
		"""
		Calculate optimal position size using Kelly Criterion

		Returns:
		--------
		float : Position size as fraction of equity (e.g., 0.02 = 2%)
		"""
		if len(self.recent_trades) < 10:  # Need minimum trades for statistical significance
			return 0.02  # Default 2% position size

		trades = list(self.recent_trades)

		# Calculate win rate (W)
		wins = sum(1 for trade in trades if trade > 0)
		w = wins / len(trades)

		# Calculate average win and average loss
		winning_trades = [trade for trade in trades if trade > 0]
		losing_trades = [trade for trade in trades if trade < 0]

		if not winning_trades or not losing_trades:
			return 0.02  # Default position size if no wins or losses

		avg_win = np.mean(winning_trades)
		avg_loss = abs(np.mean(losing_trades))

		# Calculate win/loss ratio (R)
		r = avg_win / avg_loss if avg_loss > 0 else 1.0

		# Apply Kelly Criterion formula
		kelly_percentage = w - ((1 - w) / r)

		# Apply safety fraction (e.g., 25% Kelly)
		kelly_percentage *= self.kelly_fraction

		# Ensure position size is within bounds
		kelly_percentage = max(self.min_position_size, kelly_percentage)
		kelly_percentage = min(self.max_position_size, kelly_percentage)

		# Never use negative Kelly (would mean betting against yourself)
		return max(0.0, kelly_percentage)

	def get_statistics(self) -> dict:
		"""Get current statistics for monitoring"""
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
	"""
	اندیکاتور پیش‌بینی مدت روند
	"""

	def __init__(
		self,
		smoothing_length: int = 35,
		trend_sensitivity: int = 3,
		sample_size: int = 15
	):
		"""
		پارامترها:
		-----------
		smoothing_length : int
			طول HMA برای هموارسازی (پیش‌فرض: 35)
		trend_sensitivity : int
			حساسیت تشخیص روند - تعداد کندل‌های متوالی (پیش‌فرض: 3)
		sample_size : int
			تعداد نمونه‌های گذشته برای محاسبه میانگین (پیش‌فرض: 15)
		"""
		self.smoothing_length = smoothing_length
		self.trend_sensitivity = trend_sensitivity
		self.sample_size = sample_size

		# آرایه‌های ذخیره طول روندها
		self.bullish_durations: deque = deque(maxlen=sample_size)
		self.bearish_durations: deque = deque(maxlen=sample_size)

	def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
		"""
		محاسبه اندیکاتور روی دیتافریم

		پارامترها:
		-----------
		df : pd.DataFrame
			دیتافریم با ستون 'close'

		خروجی:
		-------
		pd.DataFrame با ستون‌های جدید
		"""
		result = df.copy()

		# محاسبه HMA
		result['hma'] = hull_moving_average(result['close'], self.smoothing_length)

		# تشخیص روند
		rising = is_rising(result['hma'], self.trend_sensitivity)
		falling = is_falling(result['hma'], self.trend_sensitivity)

		# تعیین روند (True = صعودی، False = نزولی، None = نامشخص)
		result['trend'] = None
		result.loc[rising, 'trend'] = True
		result.loc[falling, 'trend'] = False

		# پر کردن مقادیر خالی با روند قبلی
		result['trend'] = result['trend'].ffill()

		# شمارش مدت روند و محاسبه میانگین‌ها
		self._calculate_trend_metrics(result)

		return result

	def _calculate_trend_metrics(self, df: pd.DataFrame) -> None:
		"""
		محاسبه متریک‌های روند شامل مدت و پیش‌بینی
		"""
		trend_count = 0
		prev_trend = None

		trend_counts = []
		bullish_avg = []
		bearish_avg = []
		trend_change = []
		probable_length = []
		exhaustion_warnings = []

		# Reset deques
		self.bullish_durations.clear()
		self.bearish_durations.clear()

		for idx, row in df.iterrows():
			current_trend = row['trend']

			# بررسی تغییر روند
			if prev_trend is not None and current_trend != prev_trend:
				# ذخیره مدت روند قبلی
				if prev_trend == True:  # روند صعودی تمام شد
					self.bullish_durations.append(trend_count)
				elif prev_trend == False:  # روند نزولی تمام شد
					self.bearish_durations.append(trend_count)

				trend_count = 0
				trend_change.append(True)
			else:
				trend_change.append(False)

			# افزایش شمارنده
			if current_trend is not None:
				trend_count += 1

			trend_counts.append(trend_count)

			# محاسبه میانگین‌ها
			bull_avg = np.mean(list(self.bullish_durations)) if self.bullish_durations else 0
			bear_avg = np.mean(list(self.bearish_durations)) if self.bearish_durations else 0

			bullish_avg.append(bull_avg)
			bearish_avg.append(bear_avg)

			# طول احتمالی بر اساس روند فعلی
			if current_trend == True:
				probable_length.append(bull_avg)
			elif current_trend == False:
				probable_length.append(bear_avg)
			else:
				probable_length.append(0)

			# هشدار خستگی روند
			exhaustion_warning = False
			if current_trend is not None and probable_length[-1] > 0:
				exhaustion_threshold = probable_length[-1] * 0.8  # 80% threshold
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
		"""
		دریافت وضعیت فعلی روند

		خروجی:
		-------
		dict با اطلاعات روند فعلی
		"""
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
		"""
		تصمیم‌گیری برای خروج از موقعیت بر اساس پیش‌بینی مدت روند

		پارامترها:
		-----------
		df : pd.DataFrame
			دیتافریم تحلیل شده
		position_type : str
			نوع موقعیت ('long' یا 'short')

		خروجی:
		-------
		tuple[bool, str] : (آیا باید خارج شد، دلیل خروج)
		"""
		if df.empty:
			return False, ""

		last_row = df.iloc[-1]
		current_trend = last_row['trend']
		trend_duration = int(last_row['trend_count'])
		probable_length = round(last_row['probable_length'], 1)
		exhaustion_warning = bool(last_row.get('trend_exhaustion_warning', False))

		# FIRST SIGN OF DANGER: Trend exhaustion warning
		if exhaustion_warning:
			if position_type == 'long' and current_trend == True:
				return True, f"Trend exhaustion warning: Duration ({trend_duration}) > 80% of average ({probable_length * 0.8:.1f})"
			elif position_type == 'short' and current_trend == False:
				return True, f"Trend exhaustion warning: Duration ({trend_duration}) > 80% of average ({probable_length * 0.8:.1f})"

		# Trend reversal (change in direction)
		if 'trend_change' in last_row and last_row['trend_change']:
			if position_type == 'long' and current_trend == False:
				return True, "Trend reversed from bullish to bearish - exit long"
			elif position_type == 'short' and current_trend == True:
				return True, "Trend reversed from bearish to bullish - exit short"

		return False, ""

	def should_skip_entry(self, df: pd.DataFrame, position_type: str) -> tuple[bool, str]:
		"""
		بررسی اینکه آیا باید از ورود به معامله صرف نظر کرد

		پارامترها:
		-----------
		df : pd.DataFrame
			دیتافریم تحلیل شده
		position_type : str
			نوع موقعیت مورد نظر ('long' یا 'short')

		خروجی:
		-------
		tuple[bool, str] : (آیا باید صرف نظر کرد، دلیل)
		"""
		if df.empty:
			return False, ""

		last_row = df.iloc[-1]
		probable_length = round(last_row['probable_length'], 1)

		# Skip if predicted trend duration is too short (less than 3 bars = 15 minutes)
		min_trend_duration = 3
		if probable_length < min_trend_duration:
			return True, f"Trend too short: predicted duration ({probable_length}) < minimum ({min_trend_duration})"

		return False, ""


class MtfScalper_TrendOptimized(IStrategy):
	"""
	Optimized version with Kelly Criterion + Trend Duration Forecast
	Layered approach: Trend Duration (Primary) + Order Flow (Secondary) + Kelly (Position Sizing)
	"""
	INTERFACE_VERSION = 3

	# Base timeframe
	timeframe = "5m"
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

	# Risk per trade (baseline)
	risk_per_trade: float = 0.02

	def __init__(self, config: dict) -> None:
		super().__init__(config)

		# Initialize Kelly Calculator with hyperopt parameters
		self.kelly_calculator = KellyCriterionCalculator(
			lookback_trades=self.kelly_lookback_trades.value,
			kelly_fraction=float(self.kelly_fraction.value),
			min_position_size=float(self.kelly_min_position.value),
			max_position_size=float(self.kelly_max_position.value)
		)

		# Initialize Trend Duration Forecaster with hyperopt parameters
		self.trend_forecaster = TrendDurationForecast(
			smoothing_length=self.trend_smoothing_length.value,
			trend_sensitivity=self.trend_sensitivity.value,
			sample_size=self.trend_sample_size.value
		)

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
		dataframe["macd"] = macd_data["macd"]  # Only the main line
		dataframe["roc"] = ta.ROC(dataframe, timeperiod=2)
		dataframe["momentum"] = ta.MOM(dataframe, timeperiod=4)
		dataframe["bb_upper"], _, dataframe["bb_lower"] = ta.BBANDS(dataframe, timeperiod=20)
		dataframe["cci"] = ta.CCI(dataframe, timeperiod=20)
		dataframe["stoch"] = ta.STOCH(dataframe)["slowk"]
		dataframe["obv"] = ta.OBV(dataframe)

		# Normalization (z-score) - only numeric columns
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

		# Momentum-Strength filter: ABS(log_return 20bar) / ATR(20) > 0.6
		dataframe["momentum_strength"] = abs(dataframe["close"].pct_change(20)) / dataframe["atr"]

		# --- New Feature Engineering ---
		# Returns lagged
		for lag in [1, 3, 5, 10]:
			dataframe[f'return_lag_{lag}'] = dataframe['close'].pct_change(lag)

		# Rolling volatility
		for w in [30, 60, 120]:
			dataframe[f'vol_{w}'] = dataframe['close'].pct_change().rolling(w).std()

		# Volume features
		dataframe['vol_change_1'] = dataframe['volume'].pct_change(1)
		for w in [30, 60]:
			dataframe[f'vol_mean_{w}'] = dataframe['volume'].rolling(w).mean()
			dataframe[f'vol_over_mean_{w}'] = dataframe['volume'] / (dataframe[f'vol_mean_{w}'] + 1e-9)

		# EMA diff
		dataframe['ema_10'] = ta.EMA(dataframe, timeperiod=10)
		dataframe['ema_30'] = ta.EMA(dataframe, timeperiod=30)
		dataframe['ema_diff_10_30'] = dataframe['ema_10'] - dataframe['ema_30']

		# Spread proxy (high-low)
		dataframe['hl_spread'] = (dataframe['high'] - dataframe['low']) / ((dataframe['high'] + dataframe['low']) / 2 + 1e-9)

		# --- Advanced Features ---
		# Lagged RSI
		for lag in [3, 5]:
			dataframe[f'rsi_lag_{lag}'] = dataframe['rsi'].shift(lag)

		# MACD histogram
		macd, macdsignal, macdhist = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
		dataframe['macd_hist'] = macdhist

		# Improved spread proxy: rolling average of hl_spread
		dataframe['hl_spread_mean_30'] = dataframe['hl_spread'].rolling(30).mean()
		dataframe['hl_spread_over_mean'] = dataframe['hl_spread'] / (dataframe['hl_spread_mean_30'] + 1e-9)

		# Fillna
		dataframe.fillna(0, inplace=True)

		# --- TREND DURATION FORECAST INTEGRATION ---
		# Apply trend duration forecasting
		dataframe = self.trend_forecaster.calculate(dataframe)

		# Update exhaustion threshold based on hyperopt parameter
		exhaustion_threshold = float(self.trend_exhaustion_threshold.value)
		dataframe['trend_exhaustion_warning'] = (
			dataframe['trend_count'] > (dataframe['probable_length'] * exhaustion_threshold)
		) & (dataframe['probable_length'] > 0)

		# --- Order Flow Analysis Integration ---
		# Initialize Order Flow Analyzer if not already done
		if not hasattr(self, 'orderflow_analyzer'):
			self.orderflow_analyzer = OrderFlowAnalyzer(timeframe=self.timeframe)

		# Get orderbook data if available (live/dry run only)
		orderbook = None
		try:
			if hasattr(self.dp, 'orderbook'):
				orderbook = self.dp.orderbook(metadata['pair'], 20)
		except:
			pass  # Graceful fallback if orderbook not available

		# Apply Order Flow Analysis
		dataframe = self.orderflow_analyzer.generate_all_signals(
			dataframe,
			orderbook=orderbook
		)

		return dataframe

	def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		dataframe["enter_long"] = 0
		dataframe["enter_short"] = 0

		# --- TREND DURATION FILTER (Primary) ---
		# Check if we should skip entry based on trend duration prediction
		skip_long, skip_long_reason = self.trend_forecaster.should_skip_entry(dataframe, 'long')
		skip_short, skip_short_reason = self.trend_forecaster.should_skip_entry(dataframe, 'short')

		# --- TREND CONDITIONS ---
		# Trend conditions base TF
		main_trend_up = (dataframe["ema_fast"] > dataframe["ema_slow"]) & (dataframe["close"] > dataframe["ema_trend"])
		main_trend_down = (dataframe["ema_fast"] < dataframe["ema_slow"]) & (dataframe["close"] < dataframe["ema_trend"])
		main_strong_trend_buy = dataframe["adx"] > float(self.adx_thr_buy.value)
		main_strong_trend_sell = dataframe["adx"] > float(self.adx_thr_sell.value)

		# Confirmation 15m
		confirm_trend_up = dataframe["ema_fast_15m"] > dataframe["ema_slow_15m"]
		confirm_trend_down = dataframe["ema_fast_15m"] < dataframe["ema_slow_15m"]
		confirm_strong_trend_buy = dataframe["adx_15m"] > float(self.adx_thr_buy.value)
		confirm_strong_trend_sell = dataframe["adx_15m"] > float(self.adx_thr_sell.value)

		# Filter 1h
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
		# Buy conditions (long positions)
		buy_cond = (
			aligned_bullish
			& main_strong_trend_buy
			& confirm_strong_trend_buy
			& filter_strong_trend_buy
			& (dataframe["rsi"] > float(self.buy_rsi.value))
			& (dataframe["close"] > dataframe["open"])
			& volatility_filter
			& (~skip_long)  # Trend duration filter
		)

		# Sell conditions (short positions)
		sell_cond = (
			aligned_bearish
			& main_strong_trend_sell
			& confirm_strong_trend_sell
			& filter_strong_trend_sell
			& (dataframe["rsi"] < float(self.sell_rsi.value))
			& (dataframe["close"] < dataframe["open"])
			& volatility_filter
			& (~skip_short)  # Trend duration filter
		)

		dataframe.loc[buy_cond, "enter_long"] = 1
		dataframe.loc[sell_cond, "enter_short"] = 1

		return dataframe

	def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
		# Use custom_stoploss for ATR-based exits; keep exit columns empty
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

	# --- LAYERED EXIT STRATEGY ---
	def custom_stoploss(
		self,
		pair: str,
		trade,  # Trade
		current_time: datetime,
		current_rate: float,
		current_profit: float,
		**kwargs,
	) -> float:
		"""
		Layered exit strategy:
		Layer 1 (Primary): Trend Duration Forecast - First sign of danger
		Layer 2 (Secondary): Order Flow signals - Confirmation/acceleration
		Layer 3 (Safety): Standard ATR/Time stops - Backup
		"""
		# Need candle ATR around current bar; fallback to static stoploss if not available
		if trade is None or trade.open_date_utc is None:
			return self.stoploss

		try:
			# Get latest analyzed dataframe
			dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
			if dataframe is None or dataframe.empty:
				return self.stoploss
			last = dataframe.iloc[-1]
			atr_val = float(last.get("atr", 0.0))
			if atr_val <= 0:
				return self.stoploss

			# --- LAYER 1: TREND DURATION FORECAST (PRIMARY) ---
			position_type = 'long' if trade.is_long else 'short'
			should_exit, exit_reason = self.trend_forecaster.should_exit_position(dataframe, position_type)

			if should_exit:
				# Record trade result for Kelly before exit
				self.kelly_calculator.add_trade_result(current_profit)
				return 0.0  # Exit immediately - First sign of danger!

			# --- LAYER 2: ORDER FLOW SIGNALS (SECONDARY/CONFIRMATION) ---
			if hasattr(self, 'orderflow_analyzer') and 'early_exit_signal' in last:
				early_exit_signal = int(last.get("early_exit_signal", 0))
				exhaustion_signal = int(last.get("exhaustion_signal", 0))
				cvd_signal = int(last.get("cvd_signal", 0))
				absorption_signal = int(last.get("absorption_signal", 0))
				imbalance_signal = int(last.get("imbalance_signal", 0))
				stop_hunt_signal = int(last.get("stop_hunt_signal", 0))

				# Calculate signal confidence
				signal_strength = float(last.get("orderflow_signal_strength", 0))
				signal_confidence = min(100, abs(signal_strength) * 100)

				# IMMEDIATE EXIT on Stop Hunt detection (highest priority)
				if stop_hunt_signal != 0:
					if (trade.is_long and stop_hunt_signal < 0) or (trade.is_short and stop_hunt_signal > 0):
						self.kelly_calculator.add_trade_result(current_profit)
						return 0.0  # Exit immediately

				# Exit with strong adverse Order Flow signals (confirms trend danger)
				if signal_confidence > 75:  # Only very strong signals
					if trade.is_long and (exhaustion_signal < 0 or cvd_signal < 0):
						self.kelly_calculator.add_trade_result(current_profit)
						return 0.0  # Take profit/cut loss early
					elif trade.is_short and (exhaustion_signal > 0 or cvd_signal > 0):
						self.kelly_calculator.add_trade_result(current_profit)
						return 0.0  # Take profit/cut loss early

			# --- LAYER 3: STANDARD SAFETY MECHANISMS ---
			# Time-Stop: Use trend-aware timeout
			open_time = trade.open_date_utc
			elapsed_bars = int((current_time - open_time).total_seconds() / (5 * 60))  # 5m bars

			# Get trend duration info
			trend_status = self.trend_forecaster.get_current_status(dataframe)
			avg_duration = trend_status.get('avg_bullish_duration' if trade.is_long else 'avg_bearish_duration', 12)

			# Use 1.2x average trend duration as timeout (more patient than original)
			trend_timeout = max(15, int(avg_duration * 1.2))  # At least 15 bars (75 minutes)

			if elapsed_bars >= trend_timeout:
				self.kelly_calculator.add_trade_result(current_profit)
				return 0.0  # Exit if trend is taking too long

			# Dynamic stoploss: Move to breakeven + profit protection
			if current_profit > 0.015:  # 1.5% profit threshold
				# Move stop to breakeven + 0.008 (0.8% profit protection)
				breakeven_plus = 0.008
				return float(breakeven_plus)

			# Standard ATR-based stop
			stop_distance = self.atr_multiplier * atr_val
			move_pct = stop_distance / current_rate
			return float(-move_pct)  # Negative for stoploss

		except Exception:
			# Fall back to static if anything goes wrong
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
			# Use Kelly Calculator to determine optimal position size
			kelly_position_size = self.kelly_calculator.calculate_kelly_position_size()

			# Get available equity
			available_equity = self.wallets.get_total_stake_amount()

			# Calculate stake based on Kelly position size
			kelly_stake = kelly_position_size * available_equity

			# Apply safety caps and constraints
			if min_stake is not None:
				kelly_stake = max(kelly_stake, float(min_stake))
			kelly_stake = min(kelly_stake, float(max_stake))

			# Never exceed reasonable multiple of proposed stake
			kelly_stake = min(kelly_stake, proposed_stake * 2.5)

			return float(kelly_stake)

		except Exception:
			# Fall back to proposed stake if anything goes wrong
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
		"""
		Called when trade exits - record result for Kelly learning
		"""
		# Record the final profit/loss for Kelly calculation
		self.kelly_calculator.add_trade_result(current_profit)

		# Log Kelly statistics periodically
		if len(self.kelly_calculator.recent_trades) % 25 == 0:
			stats = self.kelly_calculator.get_statistics()
			self.dp.send_msg(f"Kelly Update: Win Rate={stats.get('win_rate', 0):.2%}, "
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
		# Target leverage 3x, capped by exchange max
		return float(min(3.0, max_leverage))