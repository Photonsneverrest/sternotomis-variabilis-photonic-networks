@echo off
REM ---------------------------------------------------------------------------------------------
REM render_tomograms_all.bat -- full-quality renders of the four segmented tomograms for Fig. 2b,
REM in the same style as the skeleton renders (render_skeletons_blender.py, R. Schwarz).
REM   1) meshes   : scripts\paper\prepare_tomogram_render_meshes.py  (largest solid component,
REM                 Gaussian sigma 0.8 voxel, marching cubes at 0.5, 12.6 nm voxels, um units)
REM   2) renders  : scripts\paper\render_skeletons_blender.py in Blender (Cycles, transparent, individual)
REM   3) copies   : <name>_network_render.png -> data\images\renders\<name>_tomogram_render.png
REM                 mesh_manifest.json         -> data\images\renders\render_manifest.json  (scale bars)
REM Then: python scripts\paper\make_paper_figures.py --only 2
REM Edit the three paths below if needed. Yellow at --surface-step 1 has ~19 M triangles; if Blender
REM runs out of memory, use --decimate-ratio 0.5 or SURFACE_STEP=2.
REM ---------------------------------------------------------------------------------------------
setlocal
set REPO=C:\Users\SchwarzN\GitHub\s_var_rep
set BLENDER=C:\Program Files\Blender Foundation\Blender 4.5\blender.exe
set PYTHON=python
set SURFACE_STEP=1
set MESH_DIR=%REPO%\results\renders\tomogram_meshes
set OUT_DIR=%REPO%\results\renders\tomogram_renders
set IMG_DIR=%REPO%\data\images\renders

if not exist "%IMG_DIR%" mkdir "%IMG_DIR%"
"%PYTHON%" "%REPO%\scripts\paper\prepare_tomogram_render_meshes.py" --structures-dir "%REPO%\data\structures\tomography" --output-dir "%MESH_DIR%" --surface-step %SURFACE_STEP% || goto :error
REM 16 Dec 2026: --normalize-extent 1.55 --overview-lighting and the 46/36 deg camera give every tomogram the lighting
REM and view of the skeleton overview, so the colours match the skeleton renders (before, the 6.5 um yellow tomogram was
REM lit ~4x more weakly and looked orange). Scale bars are unaffected: 1 px = 1.55 * mesh_extent_um / 1800.
"%BLENDER%" --background --python "%REPO%\scripts\paper\render_skeletons_blender.py" -- --mesh-dir "%MESH_DIR%" --output-dir "%OUT_DIR%" --engine cycles --samples 256 --resolution 1800 --transparent --individual-only --decimate-ratio 0.7 --normalize-extent 1.55 --overview-lighting --camera-elevation-deg 46 --camera-azimuth-deg 36 || goto :error
for %%S in (DarkGreen Turquoise Yellow DB) do copy /Y "%OUT_DIR%\%%S_network_render.png" "%IMG_DIR%\%%S_tomogram_render.png" >nul || goto :error
copy /Y "%MESH_DIR%\mesh_manifest.json" "%IMG_DIR%\render_manifest.json" >nul || goto :error
copy /Y "%OUT_DIR%\render_settings.json" "%IMG_DIR%\render_settings.json" >nul
echo Renders copied to %IMG_DIR%
exit /b 0
:error
echo FAILED with error %errorlevel%
exit /b 1
