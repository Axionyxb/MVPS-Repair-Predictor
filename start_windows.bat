@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto python
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 goto py312
py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 goto py311
py -3.10 -c "import sys" >nul 2>nul
if not errorlevel 1 goto py310
:python
python launch.py
goto done
:py312
py -3.12 launch.py
goto done
:py311
py -3.11 launch.py
goto done
:py310
py -3.10 launch.py
:done
pause
