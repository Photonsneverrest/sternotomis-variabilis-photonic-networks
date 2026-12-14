@chcp 65001 >nul
@echo off
setlocal EnableExtensions
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set NO_COLOR=1

set "ROOT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "PIPE=%ROOT%\fdtd_periodic_unitcell_pipeline.py"
set "PREP=%ROOT%\prepare_ud_shu_periodic_cells.py"
set "PHIOUT=%ROOT%\UD_SHU_DB_phi_screen_chi035"
set "BEETLEOUT=%ROOT%\UD_SHU_other_beetles_chi035_yp6"
set "LOG=%ROOT%\UD_SHU_night_campaign.log"
if not exist "%BEETLEOUT%" mkdir "%BEETLEOUT%"

echo [%date% %time%] Starting UD-SHU fill-fraction and beetle campaign > "%LOG%"

echo [%date% %time%] Preparing five chi=0.35 DB-scaled fill-fraction cells >> "%LOG%"
python "%PREP%" --target-sample DB --chi 0.35 --phi 0.05 0.15 0.25 0.35 0.45 --fill-mode source-folder --selection first --configs-per-condition 1 --y-periods 6 --grid-dl-nm 20 --run-time-ps 20 --output-dir "%PHIOUT%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

echo [%date% %time%] Running five fill-fraction simulations and colour analyses >> "%LOG%"
call "%PHIOUT%\periodic_run_and_colour_all.bat" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

call :run_existing DarkGreen "UD_SHU_DG_chi_screen\periodic_chi0.35_phiFolder0.45_idx00462_DarkGreen" 12.5571117159 "RI_DG.txt" || goto :fail
call :run_existing Turquoise "UD_SHU_T_chi_screen\periodic_chi0.35_phiFolder0.35_idx00511_Turquoise" 12.5903762283 "RI_T.txt" || goto :fail
call :run_existing Yellow "UD_SHU_Y_chi_screen\periodic_chi0.35_phiFolder0.25_idx01245_Yellow" 12.5877773306 "RI_Y.txt" || goto :fail

echo [%date% %time%] Campaign completed successfully. >> "%LOG%"
echo Campaign completed successfully.
exit /b 0

:run_existing
set "LABEL=%~1"
set "CASE=%~2"
set "VOX=%~3"
set "RIFILE=%~4"
set "SOURCE=%ROOT%\%CASE%"
set "NAME=%LABEL%_chi035_yp6_d20_t20_full_absorber"
echo [%date% %time%] Running %LABEL% >> "%LOG%"
python "%PIPE%" run --input-tif "%SOURCE%\unit_cell.tif" --metadata-json "%SOURCE%\metadata.json" --sample-name "%NAME%" --solid-value 255 --voxel-x-nm %VOX% --voxel-y-nm %VOX% --voxel-z-nm %VOX% --y-periods 6 --polarizations both --solid-material tabulated --solid-nk-file "%ROOT%\SternotominisVaribailis\OpticalComputations\%RIFILE%" --fluid-material fixed --n-fluid 1.0 --n-environment 1.0 --nk-wavelength-unit nm --nk-skiprows 1 --fit-range monitor --fit-min-poles 1 --fit-max-poles 6 --fit-tolerance 1e-3 --fit-max-accepted-rms 1e-2 --grid-dl-nm 20 --run-time-ps 20 --shutoff 0 --wavelength-min-nm 365 --wavelength-max-nm 950 --source-min-nm 365 --source-max-nm 950 --n-wavelengths 251 --air-buffer-um 1.0 --source-gap-um 0.50 --monitor-gap-um 0.25 --absorbing-boundary absorber --absorber-layers 40 --physical-tolerance 0.05 --fail-on-qc --output-root "%BEETLEOUT%" --folder-name "UD_SHU_other_beetles" --yes-run >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%
python "%PIPE%" colour --calculated-spectrum "%BEETLEOUT%\%NAME%_yp6_d20_t20\processed\spectra.csv" --colour-column R_unpolarized >> "%LOG%" 2>&1
exit /b %errorlevel%

:fail
echo [%date% %time%] ERROR: Campaign stopped. Inspect "%LOG%". >> "%LOG%"
echo ERROR: Campaign stopped. Inspect "%LOG%".
exit /b 1
