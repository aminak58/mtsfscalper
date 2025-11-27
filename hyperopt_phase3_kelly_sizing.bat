@echo off
echo ========================================
echo HYPEROPT PHASE 3: KELLY POSITION SIZING
echo Target: Kelly Criterion Parameters Only
echo Expected Time: 1-2 hours
echo ========================================

cd "c:\mtsfscalper"

echo Starting hyperopt with proper module structure...
echo Using relative imports for multiprocessing compatibility...
echo.

freqtrade hyperopt --config user_data/config.json --strategy MtfScalper_RealTime --hyperopt-loss OnlyProfitHyperOptLoss --spaces buy --epochs 200 --timerange 20240701-20241001 --timeframe 5m --timeframe-detail 1m --stake-amount 100 --max-open-trades 3

echo.
echo ========================================
echo PHASE 3 COMPLETED!
echo Results saved in: user_data/hyperopt_results/
echo ========================================
pause