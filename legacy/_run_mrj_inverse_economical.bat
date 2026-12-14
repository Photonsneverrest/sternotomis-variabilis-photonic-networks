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
set "OUT=%ROOT%\MRJ_inverse_DB_jammed_idx0000"
set "RESULTS=%OUT%\FDTD_results"
set "LOG=%OUT%\mrj_inverse_campaign.log"
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] Starting economical inverse-MRJ campaign > "%LOG%"
python "%PREP%" --target-sample DB --downsample-factor 2 --output-dir "%OUT%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
for /f "usebackq tokens=*" %%V in (`powershell -NoProfile -Command "(Get-Content '%OUT%\metadata.json' | ConvertFrom-Json).periodic_cell.voxel_nm_xyz[0]"`) do set "VOX=%%V"
echo [%date% %time%] Geometry check, voxel=%VOX% nm >> "%LOG%"
python "%PIPE%" geometry-check --input-tif "%OUT%\unit_cell.tif" --metadata-json "%OUT%\metadata.json" --sample-name MRJ_inverse_jammed_idx0000_DB --solid-value 255 --voxel-x-nm %VOX% --voxel-y-nm %VOX% --voxel-z-nm %VOX% --y-periods 1 --output-root "%RESULTS%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
python "%PIPE%" run --input-tif "%OUT%\unit_cell.tif" --metadata-json "%OUT%\metadata.json" --sample-name MRJ_inverse_jammed_idx0000_DB --solid-value 255 --voxel-x-nm %VOX% --voxel-y-nm %VOX% --voxel-z-nm %VOX% --y-periods 1 --polarizations both --solid-material tabulated --solid-nk-file "%ROOT%\SternotominisVaribailis\OpticalComputations\RI_DB.txt" --fluid-material fixed --n-fluid 1.0 --n-environment 1.0 --nk-wavelength-unit nm --nk-skiprows 1 --fit-range monitor --fit-min-poles 1 --fit-max-poles 6 --fit-tolerance 1e-3 --fit-max-accepted-rms 1e-2 --grid-dl-nm 25 --run-time-ps 20 --shutoff 0 --wavelength-min-nm 365 --wavelength-max-nm 950 --source-min-nm 365 --source-max-nm 950 --n-wavelengths 251 --air-buffer-um 1.0 --source-gap-um 0.50 --monitor-gap-um 0.25 --absorbing-boundary absorber --absorber-layers 40 --physical-tolerance 0.05 --fail-on-qc --output-root "%RESULTS%" --folder-name "MRJ_inverse_economical" --yes-run >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
python "%PIPE%" colour --calculated-spectrum "%RESULTS%\MRJ_inverse_jammed_idx0000_DB_yp1_d25_t20\processed\spectra.csv" --colour-column R_unpolarized >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
echo [%date% %time%] Campaign completed successfully. >> "%LOG%"
echo Campaign completed successfully.
exit /b 0
:fail
echo [%date% %time%] ERROR: Campaign stopped. Inspect "%LOG%". >> "%LOG%"
echo ERROR: Campaign stopped. Inspect "%LOG%".
exit /b 1
