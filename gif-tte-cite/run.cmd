@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "GIF_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "GIF_PYTHON=.venv\Scripts\python.exe"
if not "%~1"=="" set "PORT=%~1"
"%GIF_PYTHON%" -B -X utf8 -m application.app
set "GIF_EXIT=%ERRORLEVEL%"
popd
exit /b %GIF_EXIT%


