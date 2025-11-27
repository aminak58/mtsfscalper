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


class TrendDurationForecast:
	"""
	اندیکاتور پیش‌بینی مدت روند
	"""

	def __init__(
		self,
		smoothing_length: int = 50,
		trend_sensitivity: int = 3,
		sample_size: int = 10
	):
		"""
		پارامترها:
		-----------
		smoothing_length : int
			طول HMA برای هموارسازی (پیش‌فرض: 50)
		trend_sensitivity : int
			حساسیت تشخیص روند - تعداد کندل‌های متوالی (پیش‌فرض: 3)
		sample_size : int
			تعداد نمونه‌های گذشته برای محاسبه میانگین (پیش‌فرض: 10)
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

			prev_trend = current_trend

		df['trend_count'] = trend_counts
		df['trend_change'] = trend_change
		df['bullish_avg_duration'] = bullish_avg
		df['bearish_avg_duration'] = bearish_avg
		df['probable_length'] = probable_length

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

		if current_trend is None or probable_length <= 0:
			return False, ""

		# اگر مدت روند از 80% میانگین گذشته بیشتر شد، هشدار خستگی
		exhaustion_threshold = probable_length * 0.8

		if trend_duration > exhaustion_threshold:
			# خستگی روند detected
			if position_type == 'long' and current_trend == True:
				return True, f"Trend exhaustion warning: Duration ({trend_duration}) > 80% of average ({exhaustion_threshold:.1f})"
			elif position_type == 'short' and current_trend == False:
				return True, f"Trend exhaustion warning: Duration ({trend_duration}) > 80% of average ({exhaustion_threshold:.1f})"

		# اگر روند معکوس شد
		if 'trend_change' in last_row and last_row['trend_change']:
			if position_type == 'long' and current_trend == False:
				return True, "Trend reversed from bullish to bearish"
			elif position_type == 'short' and current_trend == True:
				return True, "Trend reversed from bearish to bullish"

		return False, ""


class MtfScalper_Trend(IStrategy):
	"""
	Trend Duration Forecast version of MtfScalper
	Implements predictive exit timing based on trend duration analysis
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

	# Parameters aligned with user's initial confirmation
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

	# Trend Duration parameters
	trend_smoothing_length: int = 50
	trend_sensitivity: int = 3
	trend_sample_size: int = 10
	trend_exhaustion_threshold: float = 0.8  # Exit at 80% of average trend duration

	# Risk per trade (standard position sizing)
	risk_per_trade: float = 0.02

	def __init__(self, config: dict) -> None:
		super().__init__(config)

		# Initialize Trend Duration Forecaster
		self.trend_forecaster = TrendDurationForecast(
			smoothing_length=self.trend_smoothing_length,
			trend_sensitivity=self.trend_sensitivity,
			sample_size=self.trend_sample_size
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

		# Additional indicators for LSTM (from Netanelshoshan/freqAI-LSTM)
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

		# --- New Feature Engineering (from user's suggestion) ---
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

		# --- Session Filter: Removed for new pairs (DOGE/SOL) as per user request ---

		# Trend conditions base TF
		main_trend_up = (dataframe["ema_fast"] > dataframe["ema_slow"]) & (dataframe["close"] > dataframe["ema_trend"])  # noqa: E501
		main_trend_down = (dataframe["ema_fast"] < dataframe["ema_slow"]) & (dataframe["close"] < dataframe["ema_trend"])  # noqa: E501
		main_strong_trend_buy = dataframe["adx"] > float(self.adx_thr_buy.value)
		main_strong_trend_sell = dataframe["adx"] > float(self.adx_thr_sell.value)

		# Confirmation 15m (columns from informative decorator are suffixed with _15m)
		confirm_trend_up = dataframe["ema_fast_15m"] > dataframe["ema_slow_15m"]
		confirm_trend_down = dataframe["ema_fast_15m"] < dataframe["ema_slow_15m"]
		confirm_strong_trend_buy = dataframe["adx_15m"] > float(self.adx_thr_buy.value)
		confirm_strong_trend_sell = dataframe["adx_15m"] > float(self.adx_thr_sell.value)

		# Filter 1h (columns suffixed with _1h)
		filter_trend_up = dataframe["ema_fast_1h"] > dataframe["ema_slow_1h"]
		filter_trend_down = dataframe["ema_fast_1h"] < dataframe["ema_slow_1h"]
		filter_strong_trend_buy = dataframe["adx_1h"] > float(self.adx_thr_buy.value)
		filter_strong_trend_sell = dataframe["adx_1h"] > float(self.adx_thr_sell.value)

		aligned_bullish = main_trend_up & confirm_trend_up & filter_trend_up
		aligned_bearish = main_trend_down & confirm_trend_down & filter_trend_down

		# Volatility filter: ATR as percentage of price (more fair for different price levels)
		atr_pct = (dataframe["atr"] / dataframe["close"]) * 100  # Convert to percentage
		volatility_filter = atr_pct < float(self.atr_threshold.value)  # Default 5% threshold

		# Simplified buy/sell conditions inspired by Pine (no lookahead, candle-close only)
		buy_cond = (
			aligned_bullish
			& main_strong_trend_buy
			& confirm_strong_trend_buy
			& filter_strong_trend_buy
			& (dataframe["rsi"] > float(self.buy_rsi.value))
			& (dataframe["close"] > dataframe["open"])
			& volatility_filter  # Dynamic volatility filter
		)

		sell_cond = (
			aligned_bearish
			& main_strong_trend_sell
			& confirm_strong_trend_sell
			& filter_strong_trend_sell
			& (dataframe["rsi"] < float(self.sell_rsi.value))
			& (dataframe["close"] < dataframe["open"])
			& volatility_filter  # Dynamic volatility filter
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

	# --- Enhanced stoploss with Trend Duration Forecast ---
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
		Stoploss with Trend Duration Forecast integration
		"""
		# Need candle ATR around current bar; fallback to static stoploss if not available
		if trade is None or trade.open_date_utc is None:
			return self.stoploss

		try:
			# Get latest analyzed dataframe to read ATR, Order Flow, and Trend signals
			dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
			if dataframe is None or dataframe.empty:
				return self.stoploss
			last = dataframe.iloc[-1]
			atr_val = float(last.get("atr", 0.0))
			if atr_val <= 0:
				return self.stoploss

			# --- TREND DURATION FORECAST EXIT LOGIC ---
			# Check if we should exit based on trend duration analysis
			position_type = 'long' if trade.is_long else 'short'
			should_exit, exit_reason = self.trend_forecaster.should_exit_position(dataframe, position_type)

			if should_exit:
				# Exit immediately based on trend duration forecast
				return 0.0

			# --- ORDER FLOW EARLY EXIT LOGIC (Secondary to Trend Forecast) ---
			if hasattr(self, 'orderflow_analyzer') and 'early_exit_signal' in last:
				early_exit_signal = int(last.get("early_exit_signal", 0))
				exhaustion_signal = int(last.get("exhaustion_signal", 0))
				cvd_signal = int(last.get("cvd_signal", 0))

				# Progressive exit thresholds based on signal strength and market conditions
				signal_strength = float(last.get("orderflow_signal_strength", 0))
				absorption_signal = int(last.get("absorption_signal", 0))
				imbalance_signal = int(last.get("imbalance_signal", 0))
				stop_hunt_signal = int(last.get("stop_hunt_signal", 0))

				# Calculate signal confidence (0-100%)
				signal_confidence = min(100, abs(signal_strength) * 100)

				# IMMEDIATE EXIT on Stop Hunt detection (highest priority)
				if stop_hunt_signal != 0:
					# Stop hunt detected - exit immediately regardless of P&L
					if (trade.is_long and stop_hunt_signal < 0) or (trade.is_short and stop_hunt_signal > 0):
						return 0.0  # Exit immediately on stop hunt against position

				# Conservative thresholds since we have trend duration forecast
				if signal_confidence > 80:  # Only very strong signals
					profit_threshold = 0.008  # 0.8%
					loss_threshold = -0.01    # -1%
				elif signal_confidence > 60:  # Strong signals
					profit_threshold = 0.015  # 1.5%
					loss_threshold = -0.015   # -1.5%
				else:  # Weak/medium signals - rely more on trend forecast
					profit_threshold = 0.025  # 2.5%
					loss_threshold = -0.02    # -2%

				# Early exit for profitable positions (more conservative)
				if current_profit > profit_threshold:
					# Strong adverse signals override trend protection
					if trade.is_long and (exhaustion_signal < 0 or cvd_signal < 0 or absorption_signal < 0):
						if signal_confidence > 70:  # Only very strong confidence
							return 0.0  # Take profit early
					elif trade.is_short and (exhaustion_signal > 0 or cvd_signal > 0 or absorption_signal > 0):
						if signal_confidence > 70:
							return 0.0  # Take profit early

				# Early exit for losing positions (more conservative)
				elif current_profit < loss_threshold:
					# Exit early if VERY strong adverse order flow signals
					if trade.is_long and (exhaustion_signal < 0 or cvd_signal < 0 or imbalance_signal < 0):
						if signal_confidence > 70:  # Only very strong confidence
							return 0.0  # Cut loss early
					elif trade.is_short and (exhaustion_signal > 0 or cvd_signal > 0 or imbalance_signal > 0):
						if signal_confidence > 70:
							return 0.0  # Cut loss early

			# --- BASE LOGIC WITH TREND-AWARE TIMEOUTS ---
			# Absolute stop distance in price units
			stop_distance = self.atr_multiplier * atr_val

			# Time-Stop: Use trend duration instead of fixed 12 bars
			open_time = trade.open_date_utc
			elapsed_bars = int((current_time - open_time).total_seconds() / (5 * 60))  # 5m bars

			# Get trend duration info
			trend_status = self.trend_forecaster.get_current_status(dataframe)
			avg_duration = trend_status.get('avg_bullish_duration' if trade.is_long else 'avg_bearish_duration', 12)

			# Use 1.5x average trend duration as timeout (more patient than fixed timeout)
			trend_timeout = max(12, int(avg_duration * 1.5))  # At least 12 bars

			if elapsed_bars >= trend_timeout:
				return 0.0  # Exit if trend is taking too long

			# Dynamic stoploss: اگر current_profit > 0.02، stop را به breakeven + 0.005 منتقل کنید
			if current_profit > 0.02:
				# Move stop to breakeven + 0.005 (0.5% profit protection)
				breakeven_plus = 0.005
				return float(breakeven_plus)

			# Percentage move to stop (from current rate)
			move_pct = stop_distance / current_rate

			# Return as fraction of stake (positive for loss)
			return float(-move_pct)  # Negative for stoploss
		except Exception:
			# Fall back to static if anything goes wrong
			return self.stoploss

	# --- Standard position sizing (Risk per trade) ---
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
			# Get latest analyzed dataframe to read ATR
			dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
			if dataframe is None or dataframe.empty:
				return proposed_stake
			last = dataframe.iloc[-1]
			atr_val = float(last.get("atr", 0.0))
			if atr_val <= 0 or current_rate <= 0:
				return proposed_stake

			# Absolute stop distance in price units
			stop_distance = self.atr_multiplier * atr_val
			if stop_distance <= 0:
				return proposed_stake

			# Percentage move to stop
			move_pct = stop_distance / current_rate
			if move_pct <= 0:
				return proposed_stake

			# Target absolute risk in stake currency (approximate equity * risk)
			# Use available stake as equity proxy respecting tradable_balance_ratio
			available_equity = self.wallets.get_total_stake_amount()
			risk_amount = max(0.0, self.risk_per_trade) * available_equity
			if risk_amount <= 0:
				return proposed_stake

			# Loss at stop ~ position_notional * move_pct = (stake * leverage) * move_pct
			desired_stake = risk_amount / max(1e-12, leverage * move_pct)

			# Safety cap: limit stake to a fraction of equity to avoid oversizing
			max_equity_cap = 0.05 * available_equity  # 5% of equity cap
			stake_cap = min(float(max_stake), max_equity_cap)

			# Respect exchange/account constraints and safety cap
			if min_stake is not None:
				desired_stake = max(desired_stake, float(min_stake))
			desired_stake = min(desired_stake, stake_cap)

			# Also never exceed a small multiple of proposed stake (gradual ramp-up)
			return float(min(desired_stake, proposed_stake * 2.0))
		except Exception:
			# Fall back to proposed if anything goes wrong
			return proposed_stake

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