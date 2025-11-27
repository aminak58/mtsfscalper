#!/usr/bin/env python3
"""
Automated comparison test for all MtfScalper variants
Tests Baseline, Kelly, Trend, Combined, and Hybrid strategies
"""

import subprocess
import json
import sys
import os
from datetime import datetime, timedelta
import pandas as pd

# Strategy variants to test
STRATEGIES = [
    "MtfScalper_Baseline",
    "MtfScalper_Kelly",
    "MtfScalper_Trend",
    "MtfScalper_TrendOptimized",
    "MtfScalper_RealTime"
]

# Test parameters
TIMERANGE = "20240701-20241201"  # Last 5 months of 2024
STAKE_AMOUNT = 100
MAX_OPEN_TRADES = 3

def run_backtest(strategy_name):
    """Run single backtest and return results"""
    print(f"\n{'='*60}")
    print(f"Testing: {strategy_name}")
    print(f"{'='*60}")

    # Create config file for this strategy
    config_path = f"user_data/config_{strategy_name.lower()}.json"
    create_strategy_config(strategy_name, config_path)

    # Run backtest
    cmd = [
        "freqtrade", "backtesting",
        "--config", config_path,
        "--strategy", strategy_name,
        "--timeframe", "5m",
        "--timerange", TIMERANGE,
        "--stake-amount", str(STAKE_AMOUNT),
        "--max-open-trades", str(MAX_OPEN_TRADES),
        "--breakdown", "day"
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)  # 30 min timeout

        if result.returncode == 0:
            print(f"[SUCCESS] {strategy_name} completed successfully")

            # Extract results from backtest report
            # Find the most recent backtest result file
            import glob
            pattern = f"user_data/backtest_results/backtest-result*.meta.json"
            result_files = glob.glob(pattern)

            if result_files:
                # Sort by modification time and get the latest
                latest_file = max(result_files, key=os.path.getmtime)
                print(f"Reading results from: {latest_file}")

                # Find corresponding zip file and extract JSON
                base_name = os.path.basename(latest_file).replace('.meta.json', '')
                zip_file = f"user_data/backtest_results/{base_name}.zip"

                if os.path.exists(zip_file):
                    # Extract and read the JSON file
                    import zipfile
                    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                        json_files = [f for f in zip_ref.namelist() if f.endswith('.json') and 'backtest-result' in f]
                        if json_files:
                            with zip_ref.open(json_files[0]) as json_file:
                                results_data = json.load(json_file)
                            return extract_key_metrics(strategy_name, results_data)

                print(f"[WARNING] Could not extract results from {zip_file}")
                return None
            else:
                print(f"[WARNING] No backtest result files found for {strategy_name}")
                return None
        else:
            print(f"[FAILED] {strategy_name} failed")
            print("STDERR:", result.stderr[-500:])  # Last 500 chars
            return None

    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] {strategy_name} timed out")
        return None
    except Exception as e:
        print(f"[ERROR] {strategy_name} crashed: {e}")
        return None

def create_strategy_config(strategy_name, config_path):
    """Create config file for specific strategy"""
    base_config = {
        "strategy": strategy_name,
        "max_open_trades": MAX_OPEN_TRADES,
        "stake_currency": "USDT",
        "stake_amount": STAKE_AMOUNT,
        "tradable_balance_ratio": 0.99,
        "fiat_display_currency": "USD",
        "dry_run": True,
        "dry_run_wallet": 10000,
        "cancel_open_orders_on_exit": False,
        "unfilledtimeout": {
            "entry": 10,
            "exit": 10,
            "exit_timeout_count": 0,
            "unit": "minutes"
        },
        "trading_mode": "futures",
        "margin_mode": "cross",
        "exchange": {
            "name": "binance",
            "key": "",
            "secret": "",
            "ccxt_config": {},
            "ccxt_async_config": {},
            "pair_whitelist": [
                "BTC/USDT:USDT",
                "ETH/USDT:USDT",
                "DOGE/USDT:USDT",
                "SOL/USDT:USDT"
            ],
            "pair_blacklist": []
        },
        "entry_pricing": {
            "price_side": "same",
            "use_order_book": True,
            "order_book_top": 1,
            "price_last_balance": 0.0,
            "check_depth_of_market": {
                "enabled": False,
                "bids_to_ask_delta": 1
            }
        },
        "exit_pricing": {
            "price_side": "same",
            "use_order_book": True,
            "order_book_top": 1
        },
        "pairlists": [
            {
                "method": "StaticPairList"
            }
        ],
        "initial_state": "running",
        "force_entry_enable": False,
        "internals": {
            "process_throttle_secs": 5
        },
        "dataformat_ohlcv": "feather",
        "datadir": "user_data/data/binance/futures",
        "user_data_dir": "user_data"
    }

    with open(config_path, 'w') as f:
        json.dump(base_config, f, indent=4)

def extract_key_metrics(strategy_name, results_data):
    """Extract key metrics from backtest results"""
    try:
        strategy_data = results_data.get("strategy", {}).get(strategy_name, {})

        if not strategy_data:
            print(f"[WARNING] No strategy data found for {strategy_name}")
            return None

        trades = strategy_data.get("trades", [])

        if not trades:
            return {
                "strategy": strategy_name,
                "total_profit": 0,
                "total_trades": 0,
                "win_rate": 0,
                "avg_profit_pct": 0,
                "avg_loss_pct": 0,
                "win_loss_ratio": 0,
                "profit_factor": 0,
                "max_drawdown": 0,
                "max_drawdown_pct": 0,
                "profit_mean_pct": 0,
                "wins": 0,
                "losses": 0
            }

        # Calculate metrics from trades
        total_profit_abs = strategy_data.get("profit_total_abs", 0)
        total_trades = strategy_data.get("total_trades", len(trades))

        winning_trades = [t for t in trades if t.get("profit_abs", 0) > 0]
        losing_trades = [t for t in trades if t.get("profit_abs", 0) < 0]

        win_rate = len(winning_trades) / len(trades) if trades else 0
        avg_profit = sum(t.get("profit_abs", 0) for t in winning_trades) / len(winning_trades) if winning_trades else 0
        avg_loss = sum(t.get("profit_abs", 0) for t in losing_trades) / len(losing_trades) if losing_trades else 0

        total_wins = sum(t.get("profit_abs", 0) for t in winning_trades)
        total_losses = sum(t.get("profit_abs", 0) for t in losing_trades)
        profit_factor = abs(total_wins / total_losses) if total_losses != 0 else float('inf')

        # Win/Loss ratio in percentage terms
        win_loss_ratio = avg_profit / abs(avg_loss) if avg_loss != 0 else float('inf')

        return {
            "strategy": strategy_name,
            "total_profit": total_profit_abs,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "avg_profit_pct": avg_profit / STAKE_AMOUNT * 100 if avg_profit != 0 else 0,
            "avg_loss_pct": avg_loss / STAKE_AMOUNT * 100 if avg_loss != 0 else 0,
            "win_loss_ratio": win_loss_ratio,
            "profit_factor": profit_factor,
            "max_drawdown": strategy_data.get("max_drawdown", 0),
            "max_drawdown_pct": strategy_data.get("max_drawdown_account", 0) * 100,
            "profit_mean_pct": strategy_data.get("profit_mean", 0) * 100,
            "wins": len(winning_trades),
            "losses": len(losing_trades)
        }

    except Exception as e:
        print(f"Error extracting metrics for {strategy_name}: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Run all comparison tests"""
    print("Starting MtfScalper Variant Comparison Test")
    print(f"Time Range: {TIMERANGE}")
    print(f"Stake Amount: {STAKE_AMOUNT} USDT")
    print(f"Strategies: {', '.join(STRATEGIES)}")

    results = []

    for strategy in STRATEGIES:
        result = run_backtest(strategy)
        if result:
            results.append(result)

    # Generate comparison report
    if results:
        print("\n" + "="*80)
        print("COMPARISON RESULTS")
        print("="*80)

        df = pd.DataFrame(results)

        # Sort by total profit (primary metric)
        df_sorted = df.sort_values("total_profit", ascending=False)

        print("\nRANKING BY TOTAL PROFIT:")
        for i, row in df_sorted.iterrows():
            profit_indicator = "[PROFIT]" if row["total_profit"] > 0 else "[LOSS]"
            print(f"{profit_indicator} {row['strategy']}: ${row['total_profit']:.2f} ({row['total_trades']} trades, {row['win_rate']:.1%} win rate)")

        print("\nKEY METRICS COMPARISON:")
        print("-" * 120)

        for i, row in df_sorted.iterrows():
            print(f"\n{row['strategy']}:")
            print(f"  Total Profit: ${row['total_profit']:.2f}")
            print(f"  Total Trades: {row['total_trades']}")
            print(f"  Win Rate: {row['win_rate']:.1%}")
            print(f"  Avg Win: {row['avg_profit_pct']:.2f}%")
            print(f"  Avg Loss: {row['avg_loss_pct']:.2f}%")
            print(f"  Win/Loss Ratio: {row['win_loss_ratio']:.2f}")
            print(f"  Profit Factor: {row['profit_factor']:.2f}")
            print(f"  Max Drawdown: {row['max_drawdown_pct']:.2f}%")

        # Save detailed results
        df_sorted.to_csv("strategy_comparison_results.csv", index=False)
        print(f"\n[SAVED] Detailed results saved to: strategy_comparison_results.csv")

        # Identify winner based on multiple criteria
        best_overall = find_best_strategy(df_sorted)
        if best_overall:
            print(f"\n[WINNER] BEST OVERALL STRATEGY: {best_overall}")

    else:
        print("\n[FAILED] No valid results obtained from any strategy tests")

def find_best_strategy(df):
    """Find best strategy based on multiple criteria"""
    if df.empty:
        return None

    # Scoring criteria (higher is better)
    def score_strategy(row):
        score = 0

        # Profit is most important (40% weight)
        if row['total_profit'] > 0:
            score += 40
        elif row['total_profit'] > -100:  # Small loss
            score += 20

        # Win rate (20% weight)
        if row['win_rate'] > 0.7:
            score += 20
        elif row['win_rate'] > 0.6:
            score += 15
        elif row['win_rate'] > 0.5:
            score += 10

        # Win/Loss ratio (20% weight)
        if row['win_loss_ratio'] > 1.2:
            score += 20
        elif row['win_loss_ratio'] > 1.0:
            score += 15
        elif row['win_loss_ratio'] > 0.8:
            score += 10

        # Profit factor (10% weight)
        if row['profit_factor'] > 1.5:
            score += 10
        elif row['profit_factor'] > 1.2:
            score += 7
        elif row['profit_factor'] > 1.0:
            score += 5

        # Drawdown control (10% weight)
        if row['max_drawdown_pct'] < 10:
            score += 10
        elif row['max_drawdown_pct'] < 15:
            score += 7
        elif row['max_drawdown_pct'] < 20:
            score += 5

        return score

    df['score'] = df.apply(score_strategy, axis=1)
    best = df.loc[df['score'].idxmax()]

    print(f"\n[SCORING] BREAKDOWN FOR WINNER ({best['strategy']}):")
    print(f"  Total Score: {best['score']}/100")

    return best['strategy']

if __name__ == "__main__":
    main()