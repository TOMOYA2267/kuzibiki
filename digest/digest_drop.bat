@echo off
rem Drag and drop video files onto this file to make a digest.
chcp 65001 > nul
python "%~dp0digest.py" %*
pause
