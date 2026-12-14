@chcp 65001 >nul
@echo off
setlocal EnableExtensions
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set NO_COLOR=1
set "ROOT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "PREP=%ROOT%\prepare_mrj_inverse_cell.py"
set "PIPE=%ROOT%\fdtd_periodic_unitcell_pipeline.py"
set "BASE=%ROOT%\MRJ_inverse_other_beetles_idx0000"
set "LOG=%BASE%\campaign.log"
if not exist "%BASE%" mkdir "%BASE%"
echo [%date% %time%] Starting MRJ other-beetle campaign > "%LOG%"
call :case DarkGreen RI_DG.txt || goto :fail
call :case Turquoise RI_T.txt || goto :fail
call :case Yellow RI_Y.txt || goto :fail
echo Completed successfully.>>"%LOG%"
exit /b 0
:case
set "LABEL=%~1"&set "RI=%~2"&set "OUT=%BASE%\%~1"
python "%PREP%" --target-sample %LABEL% --downsample-factor 2 --output-dir "%OUT%" >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%
for /f "usebackq tokens=*" %%V in (`powershell -NoProfile -Command "(Get-Content '%OUT%\metadata.json'|ConvertFrom-Json).periodic_cell.voxel_nm_xyz[0]"`) do set "VOX=%%V"
set "NAME=MRJ_inverse_jammed_idx0000_%LABEL%"
python "%PIPE%" run --input-tif "%OUT%\unit_cell.tif" --metadata-json "%OUT%\metadata.json" --sample-name "%NAME%" --solid-value 255 --voxel-x-nm %VOX% --voxel-y-nm %VOX% --voxel-z-nm %VOX% --y-periods 1 --polarizations both --solid-material tabulated --solid-nk-file "%ROOT%\SternotominisVaribailis\OpticalComputations\%RI%" --fluid-material fixed --n-fluid 1 --n-environment 1 --nk-wavelength-unit nm --nk-skiprows 1 --fit-range monitor --fit-min-poles 1 --fit-max-poles 6 --fit-tolerance 1e-3 --fit-max-accepted-rms 1e-2 --grid-dl-nm 25 --run-time-ps 20 --shutoff 0 --wavelength-min-nm 365 --wavelength-max-nm 950 --source-min-nm 365 --source-max-nm 950 --n-wavelengths 251 --air-buffer-um 1 --source-gap-um .5 --monitor-gap-um .25 --absorbing-boundary absorber --absorber-layers 40 --physical-tolerance .05 --fail-on-qc --output-root "%OUT%\FDTD_results" --folder-name MRJ_inverse_other_beetles --yes-run >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%
python "%PIPE%" colour --calculated-spectrum "%OUT%\FDTD_results\%NAME%_yp1_d25_t20\processed\spectra.csv" --colour-column R_unpolarized >> "%LOG%" 2>&1
exit /b %errorlevel%
:fail
echo ERROR: stopped. Inspect "%LOG%".
exit /b 1
