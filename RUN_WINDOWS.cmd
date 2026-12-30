@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\python.exe" goto portable
where py >nul 2>nul
if errorlevel 1 goto plain
py -3 -B -u run.py %*
goto done
:plain
python -B -u run.py %*
goto done
:portable
"runtime\python.exe" -B -u prepare_windows.py
if errorlevel 1 goto failed
"runtime\python.exe" -B -u run.py --offline %*
:done
if errorlevel 1 goto failed
echo Success. The default training report is runs\demo\report.html
if not defined MACKEY_BATCH pause
exit /b 0
:failed
echo Could not complete the run. Check the error above and README.md.
if not defined MACKEY_BATCH pause
exit /b 1
