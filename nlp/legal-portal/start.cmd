@echo off
cd /d "%~dp0"
set "npm_config_cache=%~dp0.cache"
set "TEMP=%~dp0.temp"
set "TMP=%~dp0.temp"
if not exist "%TEMP%" mkdir "%TEMP%"
call npm.cmd run dev
pause
