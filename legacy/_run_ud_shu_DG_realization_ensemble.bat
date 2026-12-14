@chcp 65001 >nul
@echo off
setlocal EnableExtensions
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set NO_COLOR=1
set "ROOT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "OUT=%ROOT%\UD_SHU_DG_ensemble_chi035_phi045"
set "LOG=%OUT%\ensemble_campaign.log"
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] Starting DG realization ensemble > "%LOG%"
python "%ROOT%\prepare_ud_shu_periodic_cells.py" --target-sample DarkGreen --chi 0.35 --phi 0.45 --fill-mode source-folder --selection spread --configs-per-condition 5 --y-periods 6 --grid-dl-nm 20 --run-time-ps 20 --output-dir "%OUT%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
call "%OUT%\periodic_run_and_colour_all.bat" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
python "%ROOT%\average_ud_shu_ensemble.py" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
echo Completed successfully.>>"%LOG%"
exit /b 0
:fail
echo ERROR: stopped. Inspect "%LOG%".
exit /b 1
