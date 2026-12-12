# Runs a script with Isaac Sim's bundled Python.
# Usage:  .\run.ps1 project\test\hello_isaac.py [args...]
#         .\run.ps1 -m pip install <package>     (installs into Isaac Sim's Python)

$IsaacPython = "C:\Sidarth\robotics\IsaacSim\_build\windows-x86_64\release\python.bat"

if ($args.Count -eq 0) {
    Write-Host "Usage: .\run.ps1 <script.py> [args...]"
    exit 1
}

& $IsaacPython @args
exit $LASTEXITCODE
