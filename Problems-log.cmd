@echo off
rem ONLY for when something goes wrong: starts the game like Play.cmd (real frames, full size), and writes what
rem happens to log.txt beside this file. Send log.txt. The log costs a little speed: use Play.cmd or Play-FSR.cmd to play.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Play.ps1" -Original -NoFsr -Log
