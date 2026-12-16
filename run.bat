@echo off
rem MPG Workbench: double-click to run from source.
rem First run makes a private Python environment in .venv (a few minutes) and
rem shows its progress here; after that this window closes straight away and
rem the results open in their own window. Other Python installs are untouched.
rem   run.bat --console   runs in this window instead (used by the build check)
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :check_reqs

set "PYEXE="
for %%V in (3.13 3.12 3.14) do (
    if not defined PYEXE (
        py -%%V -c "import sys" >nul 2>&1 && set "PYEXE=py -%%V"
    )
)
if not defined PYEXE (
    echo.
    echo Python 3.12 or newer was not found.
    echo Install Python 3.13 from https://www.python.org/downloads/windows/
    echo  - tick "Use admin privileges when installing py.exe"
    echo  - leave "Add python.exe to PATH" unticked, so your old Python stays the default
    echo Then double-click run.bat again.
    echo.
    pause
    exit /b 1
)
echo Creating the Python environment with %PYEXE% ...
%PYEXE% -m venv .venv || goto :fail
del ".venv\requirements.done" >nul 2>&1

:check_reqs
rem reinstall when requirements.txt has changed since the last install
fc /b requirements.txt ".venv\requirements.done" >nul 2>&1
if errorlevel 1 (
    echo Installing packages, this takes a few minutes the first time ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul || goto :fail
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
    copy /y requirements.txt ".venv\requirements.done" >nul
)

if /i "%~1"=="--console" (
    ".venv\Scripts\python.exe" run_workbench.py
    exit /b %errorlevel%
)
start "" ".venv\Scripts\pythonw.exe" run_gui.py %*
exit /b 0

:fail
echo.
echo Setup failed. Copy the messages above and send them to Claude.
pause
exit /b 1
