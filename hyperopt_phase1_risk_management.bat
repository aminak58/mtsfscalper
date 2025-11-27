@echo off
echo ========================================
echo HYPEROPT PHASE 1: RISK MANAGEMENT OPTIMIZATION
echo Target: Kelly + Exit Parameters
echo Expected Time: 1-3 hours
echo ========================================

cd "c:\mtsfscalper"

echo Starting hyperopt with proper module structure...
echo Using relative imports for multiprocessing compatibility...
echo.

freqtrade hyperopt --config user_data/config.json --strategy MtfScalper_RealTime --hyperopt-loss SharpeHyperOptLoss --spaces buy sell --epochs 300 --timerange 20241120-20251120 --timeframe 5m --timeframe-detail 1m --stake-amount 100 --max-open-trades 3

echo.
echo ========================================
echo PHASE 1 COMPLETED!
echo Results saved in: user_data/hyperopt_results/
echo ========================================
pause