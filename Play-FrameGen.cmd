@echo off
rem Starts VIctory with FSR and VIctory's own in-between frames (one made between each two real ones). (What Play.cmd
rem was before 12-01 evening.) Looks smoother, reacts a little later. No log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Play.ps1" %*
