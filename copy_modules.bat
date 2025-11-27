@echo off
echo ========================================
echo COPYING MODULES TO ROOT DIRECTORY
echo ========================================

cd "c:\mtsfscalper"

echo Copying orderflow_analyzer.py to root...
copy "user_data\strategies\orderflow_analyzer.py" "orderflow_analyzer.py"

echo.
echo Module copied successfully!
echo Now you can run the hyperopt files.
echo.
pause