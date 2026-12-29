@echo off
rem Starts Skinned Alive. The first time, it also makes a Python environment in the
rem venv folder beside this file, and installs what the application needs into it.
rem
rem It uses the newest Python there is an FBX module for in the vendor folder.
rem
rem Blocks in brackets are avoided on purpose, as a folder with a bracket in its name
rem would break them.

setlocal EnableExtensions DisableDelayedExpansion
title Skinned Alive

rem Other applications can set these, and they would make Python load the wrong packages
set "PYTHONHOME="
set "PYTHONPATH="

rem Stops the py command from installing a Python which is only being looked for
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYLAUNCHER_ALLOW_INSTALL="

pushd "%~dp0"
if errorlevel 1 goto no_folder
if not exist "skinned_alive\__main__.py" goto no_folder

set "VENV_PYTHON=venv\Scripts\python.exe"

rem ------------------------------------------------------------------------------------
rem The environment, which does not start if its Python has been uninstalled
rem ------------------------------------------------------------------------------------
if not exist "%VENV_PYTHON%" goto create_venv
"%VENV_PYTHON%" -c "import sys" >nul 2>nul
if "%errorlevel%"=="0" goto check_packages
echo The Python environment no longer works, so it will be made again.

:create_venv
call :find_python
if not defined PYTHON goto no_python

rem Only clear a folder which really is a Python environment
set "CLEAR="
if exist "venv\pyvenv.cfg" set "CLEAR=--clear"

echo Setting up Skinned Alive with Python %PYTHON_VERSION%. This is only needed once.
echo.
echo Making the Python environment...
%PYTHON% -m venv %CLEAR% venv
if errorlevel 1 goto venv_failed

rem ------------------------------------------------------------------------------------
rem The packages, which are installed again if requirements.txt has changed
rem ------------------------------------------------------------------------------------
:check_packages
"%VENV_PYTHON%" scripts\check_requirements.py
if "%errorlevel%"=="0" goto run

echo.
echo Installing the packages. This can take a few minutes, and needs the internet...
echo.
rem pip is missing if making the environment was interrupted
"%VENV_PYTHON%" -m pip --version >nul 2>nul
if errorlevel 1 "%VENV_PYTHON%" -m ensurepip
"%VENV_PYTHON%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto install_failed
echo.

rem ------------------------------------------------------------------------------------
:run
echo Starting Skinned Alive. Closing this window closes it too.
"%VENV_PYTHON%" -m skinned_alive %*
if not "%errorlevel%"=="0" goto run_failed
popd
exit /b 0


rem ------------------------------------------------------------------------------------
rem Finds the newest Python which can be used. Sets PYTHON to the command which runs it,
rem and PYTHON_VERSION to its version, or leaves PYTHON empty.
rem ------------------------------------------------------------------------------------
:find_python
set "PYTHON="
set "PYTHON_VERSION="
for /l %%V in (40,-1,11) do if exist "vendor\fbx.cp3%%V-win_amd64.pyd" call :try_version %%V
exit /b 0

rem Looks everywhere for one version, such as 14, unless a newer one has been found
:try_version
if defined PYTHON exit /b 0
call :try_command %1 py -3.%1
call :try_command %1 "%LOCALAPPDATA%\Programs\Python\Python3%1\python.exe"
call :try_command %1 "%ProgramFiles%\Python3%1\python.exe"
call :try_command %1 "%SystemDrive%\Python3%1\python.exe"
call :try_command %1 python3.%1
call :try_command %1 python
exit /b 0

rem Uses a command if it runs that version, and is for the same processor as the FBX modules
:try_command
if defined PYTHON exit /b 0
%2 %3 -c "import sys, sysconfig; sys.exit(sys.version_info[:2] != (3, %1) or sysconfig.get_platform() != 'win-amd64')" >nul 2>nul
if errorlevel 1 exit /b 0
set PYTHON=%2 %3
set "PYTHON_VERSION=3.%1"
exit /b 0


rem ------------------------------------------------------------------------------------
rem What can go wrong
rem ------------------------------------------------------------------------------------
:no_folder
echo The rest of Skinned Alive is not beside this file.
echo If you downloaded a zip, extract all of it first, then run this from the new folder.
goto failed

:no_python
echo Skinned Alive needs a 64-bit Python which it has an FBX module for:
echo.
for /l %%V in (11,1,40) do if exist "vendor\fbx.cp3%%V-win_amd64.pyd" echo     Python 3.%%V
echo.
echo Install the newest of these from https://www.python.org/downloads/windows/
echo and then run this again.
goto failed

:venv_failed
echo.
echo The Python environment could not be made. The reason is above.
goto failed

:install_failed
echo.
echo The packages could not be installed. The reason is above.
echo Check that you are connected to the internet, then run this again to carry on.
goto failed

:run_failed
echo.
echo Skinned Alive stopped because of a problem. The reason may be above.
goto failed

:failed
echo.
pause
exit /b 1
