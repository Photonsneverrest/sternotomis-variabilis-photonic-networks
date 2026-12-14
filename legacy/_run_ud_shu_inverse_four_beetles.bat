@chcp 65001 >nul
@echo off
setlocal EnableExtensions
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set NO_COLOR=1
set "ROOT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "PREP=%ROOT%\prepare_inverted_ud_shu_from_cell.py"
set "PIPE=%ROOT%\fdtd_periodic_unitcell_pipeline.py"
set "OUT=%ROOT%\UD_SHU_inverse_four_beetles_chi035_yp6"
set "LOG=%OUT%\inverse_campaign.log"
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] Starting inverse UD-SHU campaign > "%LOG%"
call :case DB 0.3866401920 "UD_SHU_DB_chi_screen\periodic_chi0.35_phiFolder0.35_idx00511_DB" 12.5993867946 RI_DB.txt || goto :fail
call :case DarkGreen 0.410843 "UD_SHU_DG_chi_screen\periodic_chi0.35_phiFolder0.45_idx00462_DarkGreen" 12.5571117159 RI_DG.txt || goto :fail
call :case Turquoise 0.36847 "UD_SHU_T_chi_screen\periodic_chi0.35_phiFolder0.35_idx00511_Turquoise" 12.5903762283 RI_T.txt || goto :fail
call :case Yellow 0.269608 "UD_SHU_Y_chi_screen\periodic_chi0.35_phiFolder0.25_idx01245_Yellow" 12.5877773306 RI_Y.txt || goto :fail
echo [%date% %time%] Completed successfully. >> "%LOG%"
exit /b 0
:case
set "LABEL=%~1"&set "PHI=%~2"&set "SRC=%ROOT%\%~3"&set "VOX=%~4"&set "RI=%~5"
set "CELL=%OUT%\%LABEL%_inverse_cell"&set "NAME=%LABEL%_inverse_chi035_yp6"
python "%PREP%" --input-tif "%SRC%\unit_cell.tif" --input-metadata "%SRC%\metadata.json" --target-solid-fraction %PHI% --sample-name "%NAME%" --output-dir "%CELL%" >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%
python "%PIPE%" run --input-tif "%CELL%\unit_cell.tif" --metadata-json "%CELL%\metadata.json" --sample-name "%NAME%" --solid-value 255 --voxel-x-nm %VOX% --voxel-y-nm %VOX% --voxel-z-nm %VOX% --y-periods 6 --polarizations both --solid-material tabulated --solid-nk-file "%ROOT%\SternotominisVaribailis\OpticalComputations\%RI%" --fluid-material fixed --n-fluid 1 --n-environment 1 --nk-wavelength-unit nm --nk-skiprows 1 --fit-range monitor --fit-min-poles 1 --fit-max-poles 6 --fit-tolerance 1e-3 --fit-max-accepted-rms 1e-2 --grid-dl-nm 20 --run-time-ps 20 --shutoff 0 --wavelength-min-nm 365 --wavelength-max-nm 950 --source-min-nm 365 --source-max-nm 950 --n-wavelengths 251 --air-buffer-um 1 --source-gap-um .5 --monitor-gap-um .25 --absorbing-boundary absorber --absorber-layers 40 --physical-tolerance .05 --fail-on-qc --output-root "%OUT%\FDTD_results" --yes-run >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%
python "%PIPE%" colour --calculated-spectrum "%OUT%\FDTD_results\%NAME%_yp6_d20_t20\processed\spectra.csv" --colour-column R_unpolarized >> "%LOG%" 2>&1
exit /b %errorlevel%
:fail
echo ERROR: stopped. Inspect "%LOG%".
exit /b 1
