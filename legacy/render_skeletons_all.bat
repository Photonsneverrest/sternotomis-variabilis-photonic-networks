@echo off
setlocal

REM Edit BLENDER_EXE only if Blender is installed elsewhere.
set "BLENDER_EXE=C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
set "PROJECT=C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton"
set "MESH_SCRIPT=%PROJECT%\prepare_skeleton_render_meshes.py"
set "BLENDER_SCRIPT=%PROJECT%\render_skeletons_blender.py"
set "MESH_DIR=%PROJECT%\Skeleton_Render_Meshes"
set "RENDER_DIR=%PROJECT%\Skeleton_Render_Meshes\renders"

python "%MESH_SCRIPT%" --output-dir "%MESH_DIR%" --physical-voxel-nm 12.6 --surface-step 1 && ^
"%BLENDER_EXE%" --background --python "%BLENDER_SCRIPT%" -- --mesh-dir "%MESH_DIR%" --output-dir "%RENDER_DIR%" --engine cycles --samples 256 --resolution 1800

endlocal
