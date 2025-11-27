@echo off
echo ========================================
echo FINAL BACKTEST: TEST OPTIMIZED STRATEGY
echo Running final test with best parameters
echo ========================================

cd "c:\mtsfscalper"

echo Starting backtest with proper module structure...
echo Using relative imports for compatibility...
echo.

freqtrade backtesting --config user_data/config.json --strategy MtfScalper_RealTime --timeframe 5m --timeframe-detail 1m --timerange 20240701-20241201 --stake-amount 100 --max-open-trades 3 --breakdown day --export trades

echo.
echo ========================================
echo FINAL TEST COMPLETED!
echo Results saved in: user_data/backtest_results/
echo ========================================
pause