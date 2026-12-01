@echo off
rem Starts VIctory with the game's own frames only, the 3D drawn at full size (1280x720): sharp, no FSR enlarging.
rem About a quarter fewer frames than Play-FSR.cmd (tested 12-01: 14.2 against 18.6 fps at the beach). No log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Play.ps1" -Original -NoFsr %*
