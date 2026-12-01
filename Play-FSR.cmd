@echo off
rem Starts VIctory with the game's own frames only, the 3D drawn at half size and enlarged by FSR: faster, softer.
rem (What Play-Original.cmd was.) No log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Play.ps1" -Original %*
