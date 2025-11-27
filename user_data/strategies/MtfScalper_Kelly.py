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


class MtfScalper_Kelly(IStrategy):
	"""
	Kelly Criterion version of MtfScalper
	Implements dynamic position sizing based on historical performance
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

	# Kelly Criterion parameters
	kelly_lookback_trades: int = 100
	kelly_fraction: float = 0.25  # Use 25% of full Kelly for safety
	kelly_min_position_size: float = 0.01  # 1% minimum
	kelly_max_position_size: float = 0.05  # 5% maximum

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

	def __init__(self, config: dict) -> None:
		super().__init__(config)

		# Initialize Kelly Calculator
		self.kelly_calculator = KellyCriterionCalculator(
			lookback_trades=self.kelly_lookback_trades,
			kelly_fraction=self.kelly_fraction,
			min_position_size=self.kelly_min_position_size,
			max_position_size=self.kelly_max_position_size
		)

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

	# --- ATR-based stoploss respecting futures semantics ---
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
		Stoploss with Kelly Criterion awareness
		"""
		# Need candle ATR around current bar; fallback to static stoploss if not available
		if trade is None or trade.open_date_utc is None:
			return self.stoploss

		try:
			# Get latest analyzed dataframe to read ATR and Order Flow signals
			dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
			if dataframe is None or dataframe.empty:
				return self.stoploss
			last = dataframe.iloc[-1]
			atr_val = float(last.get("atr", 0.0))
			if atr_val <= 0:
				return self.stoploss

			# --- ORDER FLOW EARLY EXIT LOGIC ---
			# Check for early exit signals based on order flow analysis
			if hasattr(self, 'orderflow_analyzer') and 'early_exit_signal' in last:
				early_exit_signal = int(last.get("early_exit_signal", 0))
				exhaustion_signal = int(last.get("exhaustion_signal", 0))
				cvd_signal = int(last.get("cvd_signal", 0))

				# --- BASELINE ORDER FLOW EARLY EXIT LOGIC ---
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
						# Record trade result for Kelly before exit
						self.kelly_calculator.add_trade_result(current_profit)
						return 0.0  # Exit immediately on stop hunt against position

				# Progressive exit strategy
				if signal_confidence > 70:  # Strong signals - ultra early exits
					profit_threshold = 0.002  # 0.2%
					loss_threshold = -0.003   # -0.3%
				elif signal_confidence > 50:  # Moderate signals - early exits
					profit_threshold = 0.005  # 0.5%
					loss_threshold = -0.006   # -0.6%
				else:  # Weak signals - standard exits
					profit_threshold = 0.01   # 1%
					loss_threshold = -0.008   # -0.8%

				# Early exit for profitable positions
				if current_profit > profit_threshold:
					# Strong adverse signals override profit protection
					if trade.is_long and (exhaustion_signal < 0 or cvd_signal < 0 or absorption_signal < 0):
						if signal_confidence > 60:  # Only take early profit with strong confidence
							self.kelly_calculator.add_trade_result(current_profit)
							return 0.0  # Take profit early
					elif trade.is_short and (exhaustion_signal > 0 or cvd_signal > 0 or absorption_signal > 0):
						if signal_confidence > 60:
							self.kelly_calculator.add_trade_result(current_profit)
							return 0.0  # Take profit early

				# Early exit for losing positions to limit damage
				elif current_profit < loss_threshold:
					# Exit early if ANY adverse order flow signals (not just strong ones)
					if trade.is_long and (exhaustion_signal < 0 or cvd_signal < 0 or imbalance_signal < 0):
						self.kelly_calculator.add_trade_result(current_profit)
						return 0.0  # Cut loss early
					elif trade.is_short and (exhaustion_signal > 0 or cvd_signal > 0 or imbalance_signal > 0):
						self.kelly_calculator.add_trade_result(current_profit)
						return 0.0  # Cut loss early

				# Exit on ANY conflicting signals regardless of P&L (more sensitive)
				conflicting_signals = (
					(exhaustion_signal != 0) or (cvd_signal != 0) or (absorption_signal != 0) or (imbalance_signal != 0)
				)
				# Reduced confidence threshold for faster exit
				if conflicting_signals and signal_confidence > 50:  # Reduced from 80
					self.kelly_calculator.add_trade_result(current_profit)
					return 0.0  # Market uncertainty - exit immediately

			# --- EXISTING LOGIC ---
			# Absolute stop distance in price units
			stop_distance = self.atr_multiplier * atr_val

			# Time-Stop: بعد از 12 بار (1 ساعت) اگر زیر breakeven، ببند
			import pandas as pd
			open_time = trade.open_date_utc
			elapsed_bars = int((current_time - open_time).total_seconds() / (5 * 60))  # 5m bars
			if elapsed_bars >= 12:
				self.kelly_calculator.add_trade_result(current_profit)
				return 0.0  # ببند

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

	# --- Kelly Criterion position sizing ---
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
			kelly_stake = min(kelly_stake, proposed_stake * 3.0)

			return float(kelly_stake)

		except Exception:
			# Fall back to proposed stake if anything goes wrong
			return proposed_stake

	# --- Trade completion callback for Kelly learning ---
	def confirm_trade_entry(self, pair: str, trade: 'Trade', order_type: str, amount: float,
						   rate: float, time_in_force: str, current_time: datetime, entry_tag: str | None,
						   side: str, **kwargs) -> bool:
		# Called when trade is entered - no action needed for Kelly
		return True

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
		if len(self.kelly_calculator.recent_trades) % 20 == 0:
			stats = self.kelly_calculator.get_statistics()
			self.dp.send_msg(f"Kelly Update: Win Rate={stats.get('win_rate', 0):.2%}, "
							f"Kelly Position={stats.get('kelly_position', 0):.2%}")

		return None