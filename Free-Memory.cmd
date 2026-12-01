@echo off
rem Closes background apps the game does not need (Edge in the background, Widgets, OneDrive, small Windows helpers),
rem so the game has more memory. Never touches the game, Claude, Windows' own parts or the Ally's own software.
rem Asks before closing Steam. Run it before you play.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Free-Memory.ps1"
