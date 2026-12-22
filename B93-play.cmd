@echo off
setlocal
cd /d "%~dp0"
set "PLAYER=%B93_PLAY_PYTHON%"
if not defined PLAYER if exist ".venv-play\Scripts\pythonw.exe" set "PLAYER=%CD%\.venv-play\Scripts\pythonw.exe"
if not defined PLAYER if exist "%USERPROFILE%\.conda\envs\env_isaaclab\pythonw.exe" set "PLAYER=%USERPROFILE%\.conda\envs\env_isaaclab\pythonw.exe"
if not defined PLAYER set "PLAYER=pythonw.exe"
start "" "%PLAYER%" -B "%~dp0scripts\b93_play.py" %*
