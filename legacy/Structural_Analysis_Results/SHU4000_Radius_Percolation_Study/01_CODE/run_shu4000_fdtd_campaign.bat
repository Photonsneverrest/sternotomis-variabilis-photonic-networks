@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem SHU4000 FDTD campaign launcher.
rem Usage: run_shu4000_fdtd_campaign.bat ACTION STUDY_RUN [GRID_NM] [FOLDER_NAME]
rem Actions: VALIDATE INSPECT GEOMETRY MATERIAL PREVIEW ESTIMATE RUN POSTPROCESS

set "ACTION=%~1"
set "STUDY_RUN=%~2"
set "GRID_NM=%~3"
set "FOLDER_NAME=%~4"

if not defined ACTION goto :usage
if not defined STUDY_RUN goto :usage
if not defined GRID_NM set "GRID_NM=20"
if not defined FOLDER_NAME set "FOLDER_NAME=campaign_d%GRID_NM%_t20"

set "CODE_DIR=%~dp0"
for %%I in ("%CODE_DIR%..\02_STUDY_RUNS\%STUDY_RUN%") do set "STUDY_RUN_DIR=%%~fI"
set "WRAPPER=%CODE_DIR%shu4000_fdtd_campaign.py"
set "PIPELINE=%CODE_DIR%fdtd_periodic_unitcell_pipeline.py"
set "NK_FILE=%CODE_DIR%..\00_INPUTS\RI_DB.txt"
set "OUTPUT_ROOT=%CODE_DIR%..\04_FDTD_CAMPAIGNS"
set "LOG_DIR=%CODE_DIR%..\03_LOGS"

if not exist "%STUDY_RUN_DIR%\02_GEOMETRIES\case_manifest.csv" (
    echo ERROR: Missing study geometry manifest:
    echo "%STUDY_RUN_DIR%\02_GEOMETRIES\case_manifest.csv"
    exit /b 2
)

if not exist "%WRAPPER%" (
    echo ERROR: Missing Python wrapper: "%WRAPPER%"
    exit /b 2
)

if not exist "%PIPELINE%" (
    echo ERROR: Missing FDTD pipeline: "%PIPELINE%"
    exit /b 2
)

if not exist "%NK_FILE%" (
    echo ERROR: Missing refractive-index file: "%NK_FILE%"
    exit /b 2
)

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found in the active environment.
    exit /b 2
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
if errorlevel 1 (
    echo ERROR: Could not create log directory.
    exit /b 3
)

if not exist "%OUTPUT_ROOT%" mkdir "%OUTPUT_ROOT%"
if errorlevel 1 (
    echo ERROR: Could not create campaign output directory.
    exit /b 3
)

set "PY_ACTION="
set "RUN_FLAG="
set "VALIDATE_FLAG="

if /I "%ACTION%"=="VALIDATE" (
    set "PY_ACTION=estimate"
    set "VALIDATE_FLAG=--validate-only"
)

if /I "%ACTION%"=="INSPECT" (
    set "PY_ACTION=inspect"
)

if /I "%ACTION%"=="GEOMETRY" (
    set "PY_ACTION=geometry-check"
)

if /I "%ACTION%"=="MATERIAL" (
    set "PY_ACTION=material-check"
)

if /I "%ACTION%"=="PREVIEW" (
    set "PY_ACTION=preview"
)

if /I "%ACTION%"=="ESTIMATE" (
    set "PY_ACTION=estimate"
)

if /I "%ACTION%"=="RUN" (
    set "PY_ACTION=run"
    set "RUN_FLAG=--yes-run"
)

if /I "%ACTION%"=="POSTPROCESS" (
    set "PY_ACTION=postprocess"
)

if not defined PY_ACTION goto :usage

for /f %%I in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%I"

if not defined STAMP (
    echo ERROR: Could not generate timestamp.
    exit /b 3
)

set "LOG=%LOG_DIR%\fdtd_%ACTION%_%STAMP%.log"

(
    echo ACTION=%ACTION%
    echo PY_ACTION=%PY_ACTION%
    echo STUDY_RUN=%STUDY_RUN%
echo STUDY_RUN_DIR=%STUDY_RUN_DIR%
    echo GRID_NM=%GRID_NM%
    echo FOLDER_NAME=%FOLDER_NAME%
    echo WRAPPER=%WRAPPER%
    echo PIPELINE=%PIPELINE%
    echo NK_FILE=%NK_FILE%
    echo OUTPUT_ROOT=%OUTPUT_ROOT%
) > "%LOG%"

python "%WRAPPER%" "%PY_ACTION%" ^
    --study-run "%STUDY_RUN_DIR%" ^
    --pipeline "%PIPELINE%" ^
    --solid-nk-file "%NK_FILE%" ^
    --output-root "%OUTPUT_ROOT%" ^
    --folder-name "%FOLDER_NAME%" ^
    --grid-dl-nm "%GRID_NM%" ^
    --run-time-ps 20 ^
    --n-wavelengths 251 ^
    %RUN_FLAG% %VALIDATE_FLAG% >> "%LOG%" 2>&1

set "RC=%ERRORLEVEL%"

type "%LOG%"

if not "%RC%"=="0" (
    echo ERROR: Campaign action failed with exit code %RC%.
    echo Log: "%LOG%"
    exit /b %RC%
)

echo Completed successfully.
echo Log: "%LOG%"
exit /b 0

:usage
echo Usage: %~nx0 ACTION STUDY_RUN [GRID_NM] [FOLDER_NAME]
echo ACTION = VALIDATE INSPECT GEOMETRY MATERIAL PREVIEW ESTIMATE RUN POSTPROCESS
echo Example: %~nx0 VALIDATE "C:\path\study_20261118_134223" 20 campaign_d20_t20
exit /b 2
