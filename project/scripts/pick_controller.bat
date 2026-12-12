@echo off
REM ============================================================================
REM  Pick controller (delta robot, FTSMC) - one script for everything.
REM
REM  Usage (from any folder, in cmd):
REM     pick_controller.bat              menu
REM     pick_controller.bat ui           interactive simulation with the control panel
REM     pick_controller.bat pipeline     same, targets through the pipeline adapter
REM     pick_controller.bat demo         GUI: spawns a box and picks it automatically
REM     pick_controller.bat tests        unit tests (IK/FK, Jacobian, dynamics, control, planner)
REM     pick_controller.bat dynamics     model vs simulator torque check
REM     pick_controller.bat tune         gain design + tuning (writes config.yaml)
REM     pick_controller.bat accept       all acceptance tests 1-6 (headless, ~25 min)
REM     pick_controller.bat quick        acceptance tests with fewer picks (~10 min)
REM     pick_controller.bat all          tests -> dynamics -> tune -> accept
REM     pick_controller.bat results      open the results folder
REM ============================================================================
setlocal
set "ISAAC_PY=C:\Sidarth\robotics\IsaacSim\_build\windows-x86_64\release\python.bat"
set "ROOT=%~dp0..\.."
set "PKG=%ROOT%\project\pick_controller"
set "RESULTS=%ROOT%\project\data\pick_controller"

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
echo  Pick controller
echo  ---------------
echo   1  ui        interactive simulation with the control panel
echo   2  pipeline  interactive, targets through the pipeline adapter
echo   3  demo      GUI: automatic spawn + pick of one box
echo   4  tests     unit tests
echo   5  dynamics  model vs simulator torque check
echo   6  tune      gain design + tuning
echo   7  accept    all acceptance tests (about 25 min)
echo   8  quick     acceptance tests, fewer picks (about 10 min)
echo   9  all       tests, dynamics, tune, accept
echo   0  results   open the results folder
echo.
set /p "CHOICE=Choose (number or name): "
if "%CHOICE%"=="1" set "CHOICE=ui"
if "%CHOICE%"=="2" set "CHOICE=pipeline"
if "%CHOICE%"=="3" set "CHOICE=demo"
if "%CHOICE%"=="4" set "CHOICE=tests"
if "%CHOICE%"=="5" set "CHOICE=dynamics"
if "%CHOICE%"=="6" set "CHOICE=tune"
if "%CHOICE%"=="7" set "CHOICE=accept"
if "%CHOICE%"=="8" set "CHOICE=quick"
if "%CHOICE%"=="9" set "CHOICE=all"
if "%CHOICE%"=="0" set "CHOICE=results"

:run
if /i "%CHOICE%"=="ui"       ( call "%ISAAC_PY%" "%PKG%\run_ui.py" & goto end )
if /i "%CHOICE%"=="pipeline" ( call "%ISAAC_PY%" "%PKG%\run_ui.py" --source=pipeline & goto end )
if /i "%CHOICE%"=="demo"     ( call "%ISAAC_PY%" "%PKG%\run_ui.py" --demo & goto end )
if /i "%CHOICE%"=="tests"    ( call :tests & goto end )
if /i "%CHOICE%"=="dynamics" ( call "%ISAAC_PY%" "%PKG%\verify_dynamics.py" & goto end )
if /i "%CHOICE%"=="tune"     ( call "%ISAAC_PY%" "%PKG%\tune.py" & goto end )
if /i "%CHOICE%"=="accept"   ( call "%ISAAC_PY%" "%PKG%\acceptance.py" & call :show & goto end )
if /i "%CHOICE%"=="quick"    ( call "%ISAAC_PY%" "%PKG%\acceptance.py" --quick & call :show & goto end )
if /i "%CHOICE%"=="results"  ( start "" "%RESULTS%" & goto end )
if /i "%CHOICE%"=="all" (
    call :tests || goto failed
    call "%ISAAC_PY%" "%PKG%\verify_dynamics.py" || goto failed
    call "%ISAAC_PY%" "%PKG%\tune.py" || goto failed
    call "%ISAAC_PY%" "%PKG%\acceptance.py"
    call :show
    goto end
)
echo Unknown choice "%CHOICE%". Run without arguments for the menu.
exit /b 1

:tests
call "%ISAAC_PY%" -m unittest discover -s "%PKG%\tests" -v
exit /b %ERRORLEVEL%

:show
echo.
echo Results: %RESULTS%\acceptance\results.md
if exist "%RESULTS%\acceptance\results.md" type "%RESULTS%\acceptance\results.md"
exit /b 0

:failed
echo.
echo A step failed - stopping (see the output above).
exit /b 1

:end
endlocal
