@chcp 65001 >nul
@echo off
setlocal EnableExtensions
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set NO_COLOR=1

set "ROOT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "PREP=%ROOT%\prepare_ud_shu_periodic_cells.py"
set "INVERT=%ROOT%\invert_ud_shu_cell_simple.py"
set "PIPE=%ROOT%\fdtd_periodic_unitcell_pipeline.py"
set "BASE=%ROOT%\UD_SHU_exact_complement_four_beetles_chi035_yp6"
set "LOG=%BASE%\campaign.log"
if not exist "%BASE%" mkdir "%BASE%"

echo [%date% %time%] Starting exact-complement UD-SHU campaign > "%LOG%"
call :case DB 0.3866401920 RI_DB.txt || goto :fail
call :case DarkGreen 0.410843 RI_DG.txt || goto :fail
call :case Turquoise 0.368470 RI_T.txt || goto :fail
call :case Yellow 0.269608 RI_Y.txt || goto :fail

echo [%date% %time%] Campaign completed successfully. >> "%LOG%"
echo Campaign completed successfully.
exit /b 0

:case
set "LABEL=%~1"
set "SPHEREPHI=%~2"
set "RIFILE=%~3"
set "DIRECT=%BASE%\%LABEL%_direct_spheres"
set "INVERSE=%BASE%\%LABEL%_exact_complement"
set "NAME=%LABEL%_chi035_spherephi%SPHEREPHI%_complement_yp6"

echo [%date% %time%] Preparing direct spheres for %LABEL%, sphere phi=%SPHEREPHI% >> "%LOG%"
python "%PREP%" --target-sample %LABEL% --chi 0.35 --phi %SPHEREPHI% --fill-mode target-sample --selection first --configs-per-condition 1 --y-periods 6 --grid-dl-nm 20 --run-time-ps 20 --output-dir "%DIRECT%" >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%

for /f "usebackq delims=" %%F in (`powershell -NoProfile -Command "(Import-Csv '%DIRECT%\periodic_cell_manifest.csv' | Select-Object -First 1).tif"`) do set "DIRECTTIF=%%F"
for %%F in ("%DIRECTTIF%") do set "DIRECTMETA=%%~dpFmetadata.json"

python "%INVERT%" --input-tif "%DIRECTTIF%" --input-metadata "%DIRECTMETA%" --output-dir "%INVERSE%" --sample-name "%NAME%" >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%

for /f "usebackq tokens=*" %%V in (`powershell -NoProfile -Command "(Get-Content '%INVERSE%\metadata.json' | ConvertFrom-Json).periodic_cell.voxel_nm_xyz[0]"`) do set "VOX=%%V"

echo [%date% %time%] Running %LABEL%, complementary material fraction approximately 1-%SPHEREPHI% >> "%LOG%"
python "%PIPE%" run --input-tif "%INVERSE%\unit_cell.tif" --metadata-json "%INVERSE%\metadata.json" --sample-name "%NAME%" --solid-value 255 --voxel-x-nm %VOX% --voxel-y-nm %VOX% --voxel-z-nm %VOX% --y-periods 6 --polarizations both --solid-material tabulated --solid-nk-file "%ROOT%\SternotominisVaribailis\OpticalComputations\%RIFILE%" --fluid-material fixed --n-fluid 1 --n-environment 1 --nk-wavelength-unit nm --nk-skiprows 1 --fit-range monitor --fit-min-poles 1 --fit-max-poles 6 --fit-tolerance 1e-3 --fit-max-accepted-rms 1e-2 --grid-dl-nm 20 --run-time-ps 20 --shutoff 0 --wavelength-min-nm 365 --wavelength-max-nm 950 --source-min-nm 365 --source-max-nm 950 --n-wavelengths 251 --air-buffer-um 1 --source-gap-um .5 --monitor-gap-um .25 --absorbing-boundary absorber --absorber-layers 40 --physical-tolerance .05 --fail-on-qc --output-root "%BASE%\FDTD_results" --folder-name "UD_SHU_exact_complement" --yes-run >> "%LOG%" 2>&1
if errorlevel 1 exit /b %errorlevel%

python "%PIPE%" colour --calculated-spectrum "%BASE%\FDTD_results\%NAME%_yp6_d20_t20\processed\spectra.csv" --colour-column R_unpolarized >> "%LOG%" 2>&1
exit /b %errorlevel%

:fail
echo [%date% %time%] ERROR: Campaign stopped. Inspect "%LOG%". >> "%LOG%"
echo ERROR: Campaign stopped. Inspect "%LOG%".
exit /b 1
