@chcp 65001 >nul
@echo off
setlocal EnableExtensions
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "NO_COLOR=1"

set "ROOT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "PREP=%ROOT%\prepare_shu4000_periodic_cell.py"
set "PIPE=%ROOT%\fdtd_periodic_unitcell_pipeline.py"
set "CELL=%ROOT%\FDTD_Periodic_UnitCells\SHU_chi0.002_phi0.63_N4000_idx0000"
set "RESULTS=%CELL%\FDTD_results"
set "LOG=%CELL%\campaign.log"
set "SOURCE=%ROOT%\SternotominisVaribailis\SamDawley_ReferenceStructures\N_4000\3D_SHU_0.002_0.63_4000_Success__0000.txt"

if not exist "%CELL%" mkdir "%CELL%"
echo [%date% %time%] Starting SHU N4000 preparation and four-material campaign > "%LOG%"

if not exist "%SOURCE%" (
  echo ERROR: Missing source coordinate table: "%SOURCE%" >> "%LOG%"
  goto :fail
)

python "%PREP%" --input-txt "%SOURCE%" --target-sample DB --phi 0.63 --target-voxel-nm 20 --peak-nmax 12 --output-dir "%CELL%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

if not exist "%CELL%\unit_cell.tif" goto :fail
if not exist "%CELL%\metadata.json" goto :fail

for /f "usebackq tokens=*" %%V in (`powershell -NoProfile -Command "(Get-Content '%CELL%\metadata.json' | ConvertFrom-Json).periodic_cell.voxel_nm_xyz[0]"`) do set "VOXX=%%V"
for /f "usebackq tokens=*" %%V in (`powershell -NoProfile -Command "(Get-Content '%CELL%\metadata.json' | ConvertFrom-Json).periodic_cell.voxel_nm_xyz[1]"`) do set "VOXY=%%V"
for /f "usebackq tokens=*" %%V in (`powershell -NoProfile -Command "(Get-Content '%CELL%\metadata.json' | ConvertFrom-Json).periodic_cell.voxel_nm_xyz[2]"`) do set "VOXZ=%%V"

call :run_material Orange RI_DB.txt || goto :fail
call :run_material Blue RI_DG.txt || goto :fail
call :run_material Green RI_T.txt || goto :fail
call :run_material Yellow RI_Y.txt || goto :fail

echo [%date% %time%] Campaign completed successfully. >> "%LOG%"
echo Campaign completed successfully.
exit /b 0

:run_material
set "LABEL=%~1"
set "RIFILE=%~2"
set "NAME=SHU4000_chi0002_phi063_%LABEL%"
echo [%date% %time%] Running %LABEL% material >> "%LOG%"
python "%PIPE%" run --input-tif "%CELL%\unit_cell.tif" --metadata-json "%CELL%\metadata.json" --sample-name "%NAME%" --solid-value 255 --voxel-x-nm %VOXX% --voxel-y-nm %VOXY% --voxel-z-nm %VOXZ% --y-periods 1 --polarizations both --solid-material tabulated --solid-nk-file "%ROOT%\SternotominisVaribailis\OpticalComputations\%RIFILE%" --fluid-material fixed --n-fluid 1 --n-environment 1 --nk-wavelength-unit nm --nk-skiprows 1 --fit-range monitor --fit-min-poles 1 --fit-max-poles 6 --fit-tolerance 1e-3 --fit-max-accepted-rms 1e-2 --grid-dl-nm 20 --run-time-ps 20 --shutoff 0 --wavelength-min-nm 365 --wavelength-max-nm 950 --source-min-nm 365 --source-max-nm 950 --n-wavelengths 251 --air-buffer-um 1 --source-gap-um 0.5 --monitor-gap-um 0.25 --absorbing-boundary absorber --absorber-layers 40 --physical-tolerance 0.05 --fail-on-qc --output-root "%RESULTS%" --folder-name "SHU4000_four_materials" --yes-run >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%
python "%PIPE%" colour --calculated-spectrum "%RESULTS%\%NAME%_yp1_d20_t20\processed\spectra.csv" --colour-column R_unpolarized >> "%LOG%" 2>&1
exit /b %errorlevel%

:fail
echo [%date% %time%] ERROR: Campaign stopped. Inspect "%LOG%". >> "%LOG%"
echo ERROR: Campaign stopped. Inspect "%LOG%".
exit /b 1
