@echo off
echo ========================================
echo HYPEROPT PHASE 4: FULL OPTIMIZATION
echo Target: All Parameters Together
echo Expected Time: 2-4 hours
echo ========================================

cd "c:\mtsfscalper"

echo Starting hyperopt with proper module structure...
echo Using relative imports for multiprocessing compatibility...
echo.

freqtrade hyperopt --config user_data/config.json --strategy MtfScalper_RealTime --hyperopt-loss SharpeHyperOptLoss --spaces all --epochs 500 --timerange 20240701-20241201 --timeframe 5m --timeframe-detail 1m --stake-amount 100 --max-open-trades 3

echo.
echo ========================================
echo PHASE 4 COMPLETED!
echo Results saved in: user_data/hyperopt_results/
echo ========================================
pause