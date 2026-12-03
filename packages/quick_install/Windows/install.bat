@echo off
rem ======================================================================
rem  PESdata one-click installer for Windows
rem
rem  What it does:
rem    1. Installs a private copy of Miniforge (Python + conda) that is
rem       used only by PESdata. It does not touch Anaconda or any other
rem       Python you may already have.
rem    2. Creates the "pesdata" environment from environment.yml.
rem    3. Checks the installation with check_install.py.
rem    4. Creates PESdata.exe and "Start PESdata.bat" in the main PESdata
rem       folder and a PESdata shortcut on your desktop.
rem  To remove PESdata again, run uninstall.bat.
rem
rem  Location: PESdata\packages\quick_install\Windows\install.bat
rem  (environment.yml, check_install.py and the icon are in
rem  packages\quick_install).
rem
rem  Run it again at any time to repair or update the installation.
rem  Requirements: Windows 10 or newer, internet connection, about 3 GB
rem  free disk space. Administrator rights are NOT required.
rem
rem  Note for editors: print paths with  call :say "..."  - plain echo breaks
rem  on folder names with & ( ). Also keep path messages outside ( ) blocks.
rem ======================================================================
setlocal EnableExtensions
title PESdata installer

rem Main PESdata folder (three levels up) and the shared quick_install folder
for %%I in ("%~dp0..\..\..") do set "APP_DIR=%%~fI"
for %%I in ("%~dp0..") do set "QI_DIR=%%~fI"
rem pushd also works for network folders (\\server\share), cd /d does not
pushd "%APP_DIR%"

set "ENV_NAME=pesdata"
set "MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe"
set "INSTALLER=%TEMP%\Miniforge3-PESdata.exe"
set "LAUNCHER=%APP_DIR%\Start PESdata.bat"
set "ENV_FILE=%QI_DIR%\environment.yml"
set "CHECK_SCRIPT=%QI_DIR%\check_install.py"
set "TOTAL_STEPS=4"

call :now T_START

if exist "%APP_DIR%\PESdata_GUI.py" goto :found_app
call :say "[ERROR] PESdata_GUI.py was not found in %APP_DIR%"
echo         Please unzip the whole PESdata folder first and run install.bat
echo         from PESdata\packages\quick_install\Windows inside it.
goto :fail
:found_app
if exist "%ENV_FILE%" goto :found_env
call :say "[ERROR] environment.yml was not found in %QI_DIR%"
goto :fail
:found_env

rem ----------------------------------------------------------------------
rem  Install location. conda does not like spaces or non-English characters
rem  in paths, and & ( ) %% ! ^ would break the generated launcher, so fall
rem  back to C:\PESdata-conda in that case.
rem ----------------------------------------------------------------------
set "ROOT="
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "$p = Join-Path $env:LOCALAPPDATA 'PESdata-conda'; if ($p -match '[^\x21-\x7E]|[&()%%!^]') { $p = Join-Path $env:SystemDrive 'PESdata-conda' }; $p"`) do set "ROOT=%%P"
if not defined ROOT set "ROOT=%SystemDrive%\PESdata-conda"
set "CONDA_CMD=%ROOT%\Scripts\conda.exe"

rem System information and free disk space
set "SYSINFO=Windows"
for /f "usebackq delims=" %%L in (`powershell -NoProfile -Command "$o = Get-CimInstance Win32_OperatingSystem; '{0}, build {1}, {2}' -f $o.Caption, $o.BuildNumber, $env:PROCESSOR_ARCHITECTURE"`) do set "SYSINFO=%%L"
set "FREE_GB="
for /f "usebackq delims=" %%F in (`powershell -NoProfile -Command "[math]::Floor((New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($env:ROOT))).AvailableFreeSpace / 1GB)"`) do set "FREE_GB=%%F"
if not defined FREE_GB set "FREE_GB=?"

echo.
echo  ==============================================================
echo   PESdata installer
echo  ==============================================================
echo   Started:           %DATE% %TIME:~0,8%
echo   System:            %SYSINFO%
call :say "  PESdata folder:    %APP_DIR%"
call :say "  Python goes to:    %ROOT%"
echo   Free disk space:   %FREE_GB% GB on %ROOT:~0,2% - about 3 GB needed
echo.
echo   The installer runs %TOTAL_STEPS% steps:
echo     1. Install Miniforge: a private Python used only by PESdata
echo     2. Install the Python packages PESdata needs
echo     3. Check that everything works
echo     4. Create PESdata.exe and the desktop shortcut
echo.
echo   [!] Depending on your computer and internet speed, the installation
echo       takes from a few minutes to about half an hour. Please do not close
echo       this window, even when nothing seems to happen for a while.
echo  ==============================================================

if "%FREE_GB%"=="?" goto :space_ok
if %FREE_GB% GEQ 3 goto :space_ok
echo.
echo   [WARNING] Only %FREE_GB% GB free on %ROOT:~0,2% - the installation may run out of space.
echo   Press any key to continue anyway, or close this window to cancel.
pause >nul
:space_ok

rem ======================================================================
rem  Step 1: Miniforge
rem ======================================================================
call :step 1 "Install Miniforge - private Python for PESdata"
if not exist "%CONDA_CMD%" goto :mf_install
echo   Miniforge is already installed in:
call :say "    %ROOT%"
echo   Skipping download. To start completely fresh, run uninstall.bat first.
goto :mf_done

:mf_install
echo   Miniforge contains Python and conda, the tool that installs packages.
echo   It goes into its own folder and is not added to PATH or registered
echo   with Windows, so it cannot interfere with other Python installations.
echo.
echo   Downloading the Miniforge installer, about 160 MB, from:
call :say "    %MINIFORGE_URL%"
echo.
where curl.exe >nul 2>&1
if errorlevel 1 goto :dl_powershell
curl.exe -L --fail --retry 3 -o "%INSTALLER%" "%MINIFORGE_URL%"
goto :dl_check
:dl_powershell
echo   - curl is not available, using PowerShell; no progress bar will be shown.
powershell -NoProfile -Command "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; $ProgressPreference = 'SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri $env:MINIFORGE_URL -OutFile $env:INSTALLER"
:dl_check
if errorlevel 1 goto :dl_failed
if not exist "%INSTALLER%" goto :dl_failed
echo.
echo   Download complete.
call :say "  Installing Miniforge to %ROOT%"
echo   This runs silently and can take several minutes. No progress is shown - please wait...
rem A half-finished earlier attempt would make the silent installer fail.
if exist "%ROOT%\" rmdir /s /q "%ROOT%"
start /wait "" "%INSTALLER%" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /NoRegistry=1 /NoShortcuts=1 /S /D=%ROOT%
del "%INSTALLER%" >nul 2>&1
if exist "%CONDA_CMD%" goto :mf_ok
echo   [ERROR] Miniforge installation failed.
echo           Antivirus software sometimes blocks it. Try again, or temporarily allow the installer.
goto :fail
:dl_failed
echo   [ERROR] Download failed. Check your internet connection or proxy settings.
goto :fail
:mf_ok
echo   Miniforge installed.
:mf_done
for /f "usebackq delims=" %%V in (`"%CONDA_CMD%" --version`) do echo   Using %%V
call :done_step

rem ======================================================================
rem  Step 2: PESdata environment
rem ======================================================================
call :step 2 "Install the Python packages for PESdata"
echo   This is usually the longest step.
echo.
echo   The package list is in:
call :say "    %ENV_FILE%"
echo   Main packages: Python 3.12, Kivy for the interface, NumPy, SciPy, pandas,
echo   xarray, matplotlib with Qt for plot windows, lmfit for fitting, h5py,
echo   fastparquet, igor2 and PyJulia - plus about 150 libraries they rely on.
echo.
if exist "%ROOT%\envs\%ENV_NAME%\python.exe" goto :env_update

echo   What you will see - this is normal:
echo     a. "Channels / Platform / Collecting package metadata / Solving environment"
echo        conda works out versions that fit together. This can take a while
echo        and may look frozen - please wait.
echo     b. "Downloading and Extracting Packages" - about 400-500 MB, with progress
echo        bars. Only the largest packages are listed, the rest show as
echo        "more hidden"; all of them are downloaded.
echo     c. "Preparing / Verifying / Executing transaction" - packages are copied
echo        into place. This can take a while without visible progress.
echo     d. "Installing pip dependencies" - PyJulia is installed with pip.
echo.
echo   Starting conda...
echo.
"%CONDA_CMD%" env create -n %ENV_NAME% -f "%ENV_FILE%" --yes
if errorlevel 1 goto :env_failed
goto :env_ok

:env_update
echo   An existing PESdata environment was found - it will be updated.
echo   Only new or changed packages are downloaded; packages no longer listed
echo   in environment.yml are removed. If nothing changed, this is quick.
echo.
echo   Starting conda...
echo.
"%CONDA_CMD%" env update -n %ENV_NAME% -f "%ENV_FILE%" --prune
if errorlevel 1 goto :env_failed
goto :env_ok

:env_failed
echo.
echo   [ERROR] Could not install the Python packages. See the messages above.
echo           Often a network problem: run install.bat again - it continues
echo           where it stopped.
goto :fail
:env_ok
echo.
echo   Packages installed in:
call :say "    %ROOT%\envs\%ENV_NAME%"
echo.
echo   Removing downloaded package archives that are no longer needed...
rem (CONDA_CMD is unquoted on purpose: ROOT never contains spaces.)
for /f "delims=" %%L in ('%CONDA_CMD% clean --all --yes 2^>nul ^| findstr /C:"Will remove"') do call :print_removed "%%L"
call :done_step

rem ======================================================================
rem  Step 3: check the installation
rem ======================================================================
call :step 3 "Check the installation"
echo   Starting the new Python and loading every package PESdata uses.
echo   The first start takes a little longer than later ones.
echo.
call "%ROOT%\Scripts\activate.bat" "%ROOT%\envs\%ENV_NAME%"
if not exist "%CHECK_SCRIPT%" goto :check_skipped
python -W ignore "%CHECK_SCRIPT%" "%APP_DIR%"
if errorlevel 1 goto :check_failed
goto :check_done
:check_skipped
echo   check_install.py not found - skipping the detailed check.
python --version
goto :check_done
:check_failed
echo.
echo   [ERROR] The check found a problem - see the list above.
echo           Run install.bat again. If the problem stays, send a screenshot
echo           of this window to the PESdata developers.
goto :fail
:check_done
set "PY_VERSION="
for /f "usebackq delims=" %%V in (`python --version 2^>^&1`) do set "PY_VERSION=%%V"
call :done_step

rem ======================================================================
rem  Step 4: launcher, PESdata.exe and desktop shortcut
rem ======================================================================
call :step 4 "Create PESdata.exe and the desktop shortcut"
 > "%LAUNCHER%" echo @echo off
>> "%LAUNCHER%" echo rem Generated by install.bat - run install.bat again if PESdata stops starting.
>> "%LAUNCHER%" echo title PESdata console - keep this window open while PESdata is running
>> "%LAUNCHER%" echo rem pushd also works for network folders, cd /d does not
>> "%LAUNCHER%" echo pushd "%%~dp0"
>> "%LAUNCHER%" echo if not exist "%ROOT%\envs\%ENV_NAME%\python.exe" (
>> "%LAUNCHER%" echo     echo PESdata is not installed yet. Please run install.bat first.
>> "%LAUNCHER%" echo     pause
>> "%LAUNCHER%" echo     exit /b 1
>> "%LAUNCHER%" echo )
>> "%LAUNCHER%" echo call "%ROOT%\Scripts\activate.bat" "%ROOT%\envs\%ENV_NAME%"
>> "%LAUNCHER%" echo rem PESdata uses IPython to switch plot windows, so start it through IPython.
>> "%LAUNCHER%" echo python -m IPython --no-banner --no-confirm-exit "PESdata_GUI.py"
>> "%LAUNCHER%" echo if errorlevel 1 (
>> "%LAUNCHER%" echo     echo.
>> "%LAUNCHER%" echo     echo PESdata closed with an error. See the messages above.
>> "%LAUNCHER%" echo     pause
>> "%LAUNCHER%" echo )
echo   Created launcher script:
call :say "    %LAUNCHER%"
echo.

rem --- Build PESdata.exe with the C# compiler included in Windows ---
set "PESDATA_EXE=%APP_DIR%\PESdata.exe"
set "PESDATA_ICON=%QI_DIR%\PESdata.ico"
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
if exist "%PESDATA_EXE%" del "%PESDATA_EXE%" >nul 2>&1
set "SHORTCUT_TARGET=%LAUNCHER%"
if not exist "%CSC%" goto :exe_no_csc
echo   Building PESdata.exe with the C# compiler that comes with Windows:
call :say "    %CSC%"
"%CSC%" /nologo /target:winexe /optimize+ /out:"%PESDATA_EXE%" /win32icon:"%PESDATA_ICON%" /reference:System.Windows.Forms.dll "%~dp0launcher.cs" >nul
if not exist "%PESDATA_EXE%" goto :exe_failed
set "SHORTCUT_TARGET=%PESDATA_EXE%"
echo   Created:
call :say "    %PESDATA_EXE%"
goto :exe_done
:exe_no_csc
echo   The Windows C# compiler was not found, so PESdata.exe was not built.
echo   The shortcut will use "Start PESdata.bat" instead - it works the same way.
goto :exe_done
:exe_failed
echo   Could not build PESdata.exe. The shortcut will use "Start PESdata.bat"
echo   instead - it works the same way.
:exe_done
echo.

rem --- Desktop shortcut ---
powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $lnk = $ws.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'PESdata.lnk')); $lnk.TargetPath = $env:SHORTCUT_TARGET; $lnk.WorkingDirectory = (Split-Path $env:LAUNCHER); $lnk.IconLocation = $env:PESDATA_ICON; $lnk.Description = 'Start PESdata'; $lnk.Save()"
if errorlevel 1 goto :lnk_failed
echo   Created desktop shortcut "PESdata".
goto :lnk_done
:lnk_failed
echo   Could not create the desktop shortcut. Start PESdata with PESdata.exe
echo   in the main PESdata folder instead.
:lnk_done
call :done_step

rem ======================================================================
rem  Summary
rem ======================================================================
echo.
echo   Measuring the disk space used - a few seconds...
set "USED_GB=?"
for /f "usebackq delims=" %%S in (`powershell -NoProfile -Command "[math]::Round(((Get-ChildItem -LiteralPath $env:ROOT -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum) / 1GB, 1)"`) do set "USED_GB=%%S"
call :elapsed "%T_START%" TOTAL_TIME

echo.
echo  ==============================================================
echo   Done! PESdata is installed.  Total time: %TOTAL_TIME%
echo  ==============================================================
echo   Start PESdata:   "PESdata" icon on your desktop, or
call :say "                   PESdata.exe in %APP_DIR%"
call :say "  Python:          %PY_VERSION% in %ROOT%\envs\%ENV_NAME%"
call :say "  Disk space used: %USED_GB% GB in %ROOT%"
echo   Update:          replace the PESdata files and run install.bat again
echo   Uninstall:       packages\quick_install\Windows\uninstall.bat
echo.
echo   A black console window opens together with PESdata. Keep it open:
echo   it shows progress messages and any errors.
echo  ==============================================================
echo.
pause
exit /b 0

:fail
echo.
echo  ==============================================================
echo   Installation did not finish. If you ask for help, please send a
echo   screenshot of this window.
echo  ==============================================================
echo.
pause
exit /b 1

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

:print_removed
rem Show a "Will remove ..." line from conda clean as "Removed ..."
set "CLEAN_LINE=%~1"
echo     %CLEAN_LINE:Will remove=Removed%
exit /b 0

:done_step
call :elapsed "%T_STEP%" STEP_TIME
echo   Step finished in %STEP_TIME%.
exit /b 0
