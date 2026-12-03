@echo off
rem ======================================================================
rem  PESdata uninstaller for Windows
rem
rem  Removes what install.bat created:
rem    - the private Python installation (PESdata-conda folder)
rem    - PESdata.exe and "Start PESdata.bat" in the main PESdata folder
rem    - the PESdata shortcut on your desktop
rem
rem  It does NOT delete the PESdata folder, your settings
rem  (packages\config.json), or any of your data and output files.
rem
rem  Note for editors: print paths with  call :say "..."  - plain echo breaks
rem  on folder names with & ( ). Also keep path messages outside ( ) blocks.
rem ======================================================================
setlocal EnableExtensions
title PESdata uninstaller
rem Main PESdata folder (three levels up)
for %%I in ("%~dp0..\..\..") do set "APP_DIR=%%~fI"
pushd "%APP_DIR%"
set "TOTAL_STEPS=3"
set "PESDATA_EXE=%APP_DIR%\PESdata.exe"
set "LAUNCHER=%APP_DIR%\Start PESdata.bat"
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('Desktop')"`) do set "DESKTOP=%%D"
set "SHORTCUT=%DESKTOP%\PESdata.lnk"

rem The two places install.bat may have used for Python
set "ROOT1=%LOCALAPPDATA%\PESdata-conda"
set "ROOT2=%SystemDrive%\PESdata-conda"

echo.
echo  ==============================================================
echo   PESdata uninstaller
echo  ==============================================================
echo   Started:         %DATE% %TIME:~0,8%
call :say "  PESdata folder:  %APP_DIR%"
echo.
echo   Looking for what install.bat created - measuring sizes takes a
echo   few seconds...
echo.

rem ----------------------------------------------------------------------
rem  Inventory
rem ----------------------------------------------------------------------
set "FOUND_ANY="
set "FOUND_ROOT1="
set "FOUND_ROOT2="
set "SIZE1=?"
set "SIZE2=?"
if exist "%ROOT1%\conda-meta\" set "FOUND_ROOT1=1"
if exist "%ROOT2%\conda-meta\" set "FOUND_ROOT2=1"
if defined FOUND_ROOT1 call :measure "%ROOT1%" SIZE1
if defined FOUND_ROOT2 call :measure "%ROOT2%" SIZE2

echo   Will be removed:
if defined FOUND_ROOT1 call :say "    [x] Private Python - %SIZE1% GB:  %ROOT1%"
if defined FOUND_ROOT2 call :say "    [x] Private Python - %SIZE2% GB:  %ROOT2%"
if not defined FOUND_ROOT1 if not defined FOUND_ROOT2 echo     [ ] Private Python:            not found
if exist "%PESDATA_EXE%" call :say "    [x] PESdata.exe:               %PESDATA_EXE%"
if not exist "%PESDATA_EXE%" echo     [ ] PESdata.exe:               not found
if exist "%LAUNCHER%" call :say "    [x] Launcher script:           %LAUNCHER%"
if not exist "%LAUNCHER%" echo     [ ] Launcher script:           not found
if exist "%SHORTCUT%" call :say "    [x] Desktop shortcut:          %SHORTCUT%"
if not exist "%SHORTCUT%" echo     [ ] Desktop shortcut:          not found
echo.
echo   Will be kept:
echo     - the PESdata folder with the program code
echo     - your settings in packages\config.json
echo     - all your data and the results PESdata saved
echo.

if defined FOUND_ROOT1 set "FOUND_ANY=1"
if defined FOUND_ROOT2 set "FOUND_ANY=1"
if exist "%PESDATA_EXE%" set "FOUND_ANY=1"
if exist "%LAUNCHER%" set "FOUND_ANY=1"
if exist "%SHORTCUT%" set "FOUND_ANY=1"
if defined FOUND_ANY goto :something_found
echo   Nothing to remove - PESdata is not installed on this computer.
goto :end
:something_found

rem Is PESdata still running from the private Python?
:check_running
set "RUNNING=0"
for /f "usebackq delims=" %%N in (`powershell -NoProfile -Command "@(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and ($_.Path.StartsWith($env:ROOT1, 'OrdinalIgnoreCase') -or $_.Path.StartsWith($env:ROOT2, 'OrdinalIgnoreCase')) }).Count"`) do set "RUNNING=%%N"
if "%RUNNING%"=="0" goto :not_running
echo   [!] PESdata - or another program from its Python - is still running.
echo       Its files cannot be deleted while it runs. Please close PESdata
echo       and its black console window now, then press any key to continue.
pause >nul
goto :check_running
:not_running

set "ANSWER="
set /p "ANSWER=  Uninstall PESdata? Type Y and press Enter: "
if /i "%ANSWER%"=="Y" goto :confirmed
echo.
echo   Cancelled - nothing was changed.
goto :end
:confirmed
call :now T_START
set "PROBLEMS=0"

rem ======================================================================
rem  Step 1: private Python
rem ======================================================================
call :step 1 "Remove the private Python installation"
if not defined FOUND_ROOT1 if not defined FOUND_ROOT2 echo   No private Python found - nothing to do.
if defined FOUND_ROOT1 call :remove_root "%ROOT1%" "%SIZE1%"
if defined FOUND_ROOT2 call :remove_root "%ROOT2%" "%SIZE2%"
call :done_step

rem ======================================================================
rem  Step 2: files in the PESdata folder
rem ======================================================================
call :step 2 "Remove PESdata.exe and the launcher script"
call :remove_file "%PESDATA_EXE%" "PESdata.exe"
call :remove_file "%LAUNCHER%" "Start PESdata.bat"
call :done_step

rem ======================================================================
rem  Step 3: desktop shortcut
rem ======================================================================
call :step 3 "Remove the desktop shortcut"
call :remove_file "%SHORTCUT%" "Desktop shortcut PESdata"
call :done_step

rem ======================================================================
rem  Summary
rem ======================================================================
call :elapsed "%T_START%" TOTAL_TIME
echo.
echo  ==============================================================
if "%PROBLEMS%"=="0" echo   Done! PESdata has been uninstalled.  Time: %TOTAL_TIME%
if not "%PROBLEMS%"=="0" echo   Finished with %PROBLEMS% problem(s) - see [!] above.  Time: %TOTAL_TIME%
echo  ==============================================================
if defined FOUND_ROOT1 echo   Disk space freed: about %SIZE1% GB
if defined FOUND_ROOT2 echo   Disk space freed: about %SIZE2% GB
echo.
echo   Kept: the PESdata folder, your settings and your data:
call :say "    %APP_DIR%"
echo   You can delete this folder yourself if you no longer need it -
echo   but check first that it contains none of your data.
echo.
echo   Also kept - small settings folders in your user folder that other
echo   Python programs may share: .kivy, .ipython and .matplotlib in
call :say "    %USERPROFILE%"
echo   They are a few MB at most and can be deleted by hand if unused.
if not "%PROBLEMS%"=="0" echo.
if not "%PROBLEMS%"=="0" echo   To retry, close all PESdata windows and run uninstall.bat again.
echo  ==============================================================

:end
echo.
pause
exit /b 0

rem ======================================================================
rem  Helper subroutines
rem ======================================================================
:say
rem Print text %1 safely, even when a path in it contains & ( ) characters
set "SAY_TEXT=%~1"
setlocal EnableDelayedExpansion
echo(!SAY_TEXT!
endlocal
exit /b 0

:measure
rem Store the size of folder %1 in GB, rounded to 0.1, in the variable named %2
set "MEASURE_DIR=%~1"
for /f "usebackq delims=" %%S in (`powershell -NoProfile -Command "[math]::Round(((Get-ChildItem -LiteralPath $env:MEASURE_DIR -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum) / 1GB, 1)"`) do set "%~2=%%S"
exit /b 0

:remove_root
rem Delete the conda folder %1 of size %2 GB
call :say "  Deleting %~1"
call :say "  %~2 GB, tens of thousands of files - this can take a few minutes."
echo   No progress is shown - please wait...
rmdir /s /q "%~1" 2>nul
if exist "%~1\" goto :remove_root_failed
echo   Removed.
exit /b 0
:remove_root_failed
call :say "  [!] Some files in %~1 could not be removed - they are probably"
echo       still in use. Close PESdata and run uninstall.bat again.
set /a PROBLEMS+=1
exit /b 0

:remove_file
rem Delete file %1, described as %2
if not exist "%~1" call :say "  %~2: not found - nothing to do."
if not exist "%~1" exit /b 0
del /f /q "%~1" 2>nul
if exist "%~1" goto :remove_file_failed
call :say "  Removed %~2:"
call :say "    %~1"
exit /b 0
:remove_file_failed
call :say "  [!] Could not remove %~2:"
call :say "      %~1"
set /a PROBLEMS+=1
exit /b 0

:now
rem Store the current time, ISO format, in the variable named %1
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format o"`) do set "%~1=%%T"
exit /b 0

:elapsed
rem Store "X min Y s" since the ISO time %1 in the variable named %2
set "PS_SINCE=%~1"
for /f "usebackq delims=" %%E in (`powershell -NoProfile -Command "$d = (Get-Date) - [datetime]::Parse($env:PS_SINCE); '{0} min {1} s' -f [int][math]::Floor($d.TotalMinutes), $d.Seconds"`) do set "%~2=%%E"
exit /b 0

:step
rem Print a step header and remember when the step started
call :now T_STEP
echo.
echo  --------------------------------------------------------------
call :say "  Step %~1 of %TOTAL_STEPS%: %~2"
echo   Started at %TIME:~0,8%
echo  --------------------------------------------------------------
exit /b 0

:done_step
call :elapsed "%T_STEP%" STEP_TIME
echo   Step finished in %STEP_TIME%.
exit /b 0
