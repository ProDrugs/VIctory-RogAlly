@echo off
rem Starts VIctory like Play-FSR.cmd, with Lossless Scaling (Steam) making in-between frames.
rem It adds a "VIctory" profile to Lossless Scaling the first time and starts Lossless Scaling if it is not running.
rem Ctrl+Alt+S (Lossless Scaling's hotkey) turns it off and on while you play.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Play.ps1" -Lsfg %*
