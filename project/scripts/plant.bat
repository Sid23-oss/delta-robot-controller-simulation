@echo off
REM ============================================================================
REM  Plant (conveyor, objects, cameras, perception, robots, bins) - one script.
REM
REM  Usage (from any folder, in cmd):
REM     plant.bat               menu
REM     plant.bat full          whole sorting cell: belt, objects, camera 1 detections,
REM                             tracker, 3 robots picking into the bins (controller\main.py)
REM     plant.bat scene         belt + objects + camera views + robots + bins, no picking
REM     plant.bat perception    belt + objects + cameras + detection windows
REM     plant.bat cameras       belt + objects + camera views
REM     plant.bat spawner       belt + objects
REM     plant.bat conveyor      belt only
REM     plant.bat robots        belt + objects + cameras + robots
REM     plant.bat headless      whole cell without GUI for 120 s, prints the summary
REM ============================================================================
setlocal
set "ISAAC_PY=C:\Sidarth\robotics\IsaacSim\_build\windows-x86_64\release\python.bat"
set "ROOT=%~dp0..\.."
set "SIM=%ROOT%\project\simulation"

if not exist "%ISAAC_PY%" (
    echo Isaac Sim python not found: %ISAAC_PY%
    echo Build Isaac Sim first, or fix ISAAC_PY at the top of this file.
    exit /b 1
)
cd /d "%ROOT%"

set "CHOICE=%~1"
if not "%CHOICE%"=="" goto run

:menu
echo.
echo  Plant
echo  -----
echo   1  full        whole sorting cell (detections, tracker, 3 robots picking)
echo   2  scene       belt, objects, camera views, robots, bins (no picking)
echo   3  perception  belt, objects, cameras, detection windows
echo   4  cameras     belt, objects, camera views
echo   5  spawner     belt and objects
echo   6  conveyor    belt only
echo   7  robots      belt, objects, cameras, robots
echo   8  headless    whole cell without GUI for 120 s
echo.
set /p "CHOICE=Choose (number or name): "
if "%CHOICE%"=="1" set "CHOICE=full"
if "%CHOICE%"=="2" set "CHOICE=scene"
if "%CHOICE%"=="3" set "CHOICE=perception"
if "%CHOICE%"=="4" set "CHOICE=cameras"
if "%CHOICE%"=="5" set "CHOICE=spawner"
if "%CHOICE%"=="6" set "CHOICE=conveyor"
if "%CHOICE%"=="7" set "CHOICE=robots"
if "%CHOICE%"=="8" set "CHOICE=headless"

:run
if /i "%CHOICE%"=="full"       ( call "%ISAAC_PY%" "%ROOT%\project\controller\main.py" & goto end )
if /i "%CHOICE%"=="scene"      ( call "%ISAAC_PY%" "%SIM%\bins.py" & goto end )
if /i "%CHOICE%"=="perception" ( call "%ISAAC_PY%" "%SIM%\cmaera_model.py" & goto end )
if /i "%CHOICE%"=="cameras"    ( call "%ISAAC_PY%" "%SIM%\camera.py" & goto end )
if /i "%CHOICE%"=="spawner"    ( call "%ISAAC_PY%" "%SIM%\spawner.py" & goto end )
if /i "%CHOICE%"=="conveyor"   ( call "%ISAAC_PY%" "%SIM%\conveyor.py" & goto end )
if /i "%CHOICE%"=="robots"     ( call "%ISAAC_PY%" "%SIM%\robot.py" & goto end )
if /i "%CHOICE%"=="headless"   ( call "%ISAAC_PY%" "%ROOT%\project\controller\main.py" --headless --seconds=120 & goto end )
echo Unknown choice "%CHOICE%". Run without arguments for the menu.
exit /b 1

:end
endlocal
