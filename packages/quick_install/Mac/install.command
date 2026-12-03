#!/bin/bash
# ======================================================================
#  PESdata one-click installer for macOS
#
#  What it does:
#    1. Installs a private copy of Miniforge (Python + conda) in
#       ~/.pesdata-conda that is used only by PESdata. It does not touch
#       Anaconda or any other Python you may already have.
#    2. Creates the "pesdata" environment from environment.yml.
#    3. Checks the installation with check_install.py.
#    4. Creates "Start PESdata.command" in the main PESdata folder and
#       PESdata.app in your Applications folder (~/Applications).
#  To remove PESdata again, run uninstall.command.
#
#  Location: PESdata/packages/quick_install/Mac/install.command
#  (environment.yml, check_install.py and the icon are in
#  packages/quick_install).
#
#  Run it again at any time to repair or update the installation.
#  Requirements: macOS 11 or newer, internet connection, about 3 GB free
#  disk space. Administrator rights are NOT required.
# ======================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
QI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"         # packages/quick_install
APP_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"  # main PESdata folder
ENV_FILE="$QI_DIR/environment.yml"
CHECK_SCRIPT="$QI_DIR/check_install.py"
ENV_NAME="pesdata"
ROOT="$HOME/.pesdata-conda"
CONDA="$ROOT/bin/conda"
LAUNCHER="$APP_DIR/Start PESdata.command"
APP_BUNDLE="$HOME/Applications/PESdata.app"
TOTAL_STEPS=4

# ---------------------------------------------------------------- helpers
duration() { printf '%d min %d s' $(( $1 / 60 )) $(( $1 % 60 )); }
step() {
    STEP_START=$SECONDS
    echo
    echo " --------------------------------------------------------------"
    echo "  Step $1 of $TOTAL_STEPS: $2"
    echo "  Started at $(date +%H:%M:%S)"
    echo " --------------------------------------------------------------"
}
done_step() { echo "  Step finished in $(duration $(( SECONDS - STEP_START )))."; }
fail() {
    echo
    echo "  [ERROR] $1"
    echo
    echo " =============================================================="
    echo "  Installation did not finish. If you ask for help, please send a"
    echo "  screenshot of this window."
    echo " =============================================================="
    echo
    read -r -p " Press Enter to close this window..." _
    exit 1
}

# ---------------------------------------------------------------- checks
cd "$APP_DIR" || fail "Could not open the PESdata folder."
[ -f "$APP_DIR/PESdata_GUI.py" ] || fail "PESdata_GUI.py was not found in $APP_DIR. Please unzip the whole PESdata folder first and run install.command from PESdata/packages/quick_install/Mac inside it."
[ -f "$ENV_FILE" ] || fail "environment.yml was not found in $QI_DIR."

case "$(uname -m)" in
    arm64)  ARCH="arm64";  CHIP="Apple Silicon" ;;
    x86_64) ARCH="x86_64"; CHIP="Intel" ;;
    *) fail "Unsupported processor type: $(uname -m)" ;;
esac
MACOS="$(sw_vers -productVersion 2>/dev/null)"
SYSINFO="macOS ${MACOS:-?}, $CHIP ($ARCH)"
FREE_GB="$(df -Pk "$HOME" 2>/dev/null | awk 'NR==2 {print int($4/1024/1024)}')"

echo
echo " =============================================================="
echo "  PESdata installer"
echo " =============================================================="
echo "  Started:           $(date '+%Y-%m-%d %H:%M:%S')"
echo "  System:            $SYSINFO"
echo "  PESdata folder:    $APP_DIR"
echo "  Python goes to:    $ROOT"
echo "  Free disk space:   ${FREE_GB:-?} GB - about 3 GB needed"
echo
echo "  The installer runs $TOTAL_STEPS steps:"
echo "    1. Install Miniforge: a private Python used only by PESdata"
echo "    2. Install the Python packages PESdata needs"
echo "    3. Check that everything works"
echo "    4. Create PESdata.app"
echo
echo "  [!] Depending on your computer and internet speed, the installation"
echo "      takes from a few minutes to about half an hour. Please do not close"
echo "      this window, even when nothing seems to happen for a while."
echo " =============================================================="

if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt 3 ]; then
    echo
    echo "  [WARNING] Only $FREE_GB GB free - the installation may run out of space."
    read -r -p "  Press Enter to continue anyway, or close this window to cancel..." _
fi

# ======================================================================
#  Step 1: Miniforge
# ======================================================================
step 1 "Install Miniforge - private Python for PESdata"
if [ -x "$CONDA" ]; then
    echo "  Miniforge is already installed in:"
    echo "    $ROOT"
    echo "  Skipping download. To start completely fresh, run uninstall.command first."
else
    URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-$ARCH.sh"
    INSTALLER="${TMPDIR:-/tmp}/Miniforge3-PESdata-$$.sh"

    echo "  Miniforge contains Python and conda, the tool that installs packages."
    echo "  It goes into its own folder and is not added to your PATH or shell"
    echo "  settings, so it cannot interfere with other Python installations."
    echo
    echo "  Downloading the Miniforge installer for $CHIP, about 100 MB, from:"
    echo "    $URL"
    echo
    curl -L --fail --retry 3 -o "$INSTALLER" "$URL" \
        || fail "Download failed. Check your internet connection or proxy settings."

    echo
    echo "  Download complete. Installing Miniforge to $ROOT (a few minutes):"
    # A half-finished earlier attempt would make the installer refuse to run.
    [ -d "$ROOT" ] && [ ! -x "$CONDA" ] && rm -rf "$ROOT"
    # The Miniforge installer prints hundreds of lines; show only its phases
    # and a package count. The full output is kept in a log in case of errors.
    MF_LOG="${TMPDIR:-/tmp}/Miniforge3-PESdata-$$.log"
    bash "$INSTALLER" -b -p "$ROOT" 2>&1 | tee "$MF_LOG" | {
        n=0
        while IFS= read -r line; do
            case "$line" in
                Unpacking*)                     echo "    $line" ;;
                Extracting*)                    n=$((n + 1)); [ $((n % 25)) -eq 0 ] && echo "    ... $n packages unpacked" ;;
                "Installing base environment"*) echo "    $n packages unpacked"; echo "    $line" ;;
                "installation finished"*)       echo "    $line" ;;
            esac
        done
    }
    if [ "${PIPESTATUS[0]}" -ne 0 ] || [ ! -x "$CONDA" ]; then
        echo; echo "  Last lines of the Miniforge installer output:"; tail -n 20 "$MF_LOG" | sed 's/^/    /'
        rm -f "$INSTALLER"
        fail "Miniforge installation failed. Full output: $MF_LOG"
    fi
    rm -f "$INSTALLER" "$MF_LOG"
    echo "  Miniforge installed."
fi
echo "  Using $("$CONDA" --version)"
done_step

# ======================================================================
#  Step 2: PESdata environment
# ======================================================================
step 2 "Install the Python packages for PESdata"
echo "  This is usually the longest step."
echo
echo "  The package list is in:"
echo "    $ENV_FILE"
echo "  Main packages: Python 3.12, Kivy for the interface, NumPy, SciPy, pandas,"
echo "  xarray, matplotlib with Qt for plot windows, lmfit for fitting, h5py,"
echo "  fastparquet, igor2 and PyJulia - plus about 150 libraries they rely on."
echo
if [ -x "$ROOT/envs/$ENV_NAME/bin/python" ]; then
    echo "  An existing PESdata environment was found - it will be updated."
    echo "  Only new or changed packages are downloaded; packages no longer listed"
    echo "  in environment.yml are removed. If nothing changed, this is quick."
    echo
    echo "  Starting conda..."
    echo
    "$CONDA" env update -n "$ENV_NAME" -f "$ENV_FILE" --prune \
        || fail "Could not install the Python packages. See the messages above. Often a network problem: run install.command again - it continues where it stopped."
else
    echo "  What you will see - this is normal:"
    echo "    a. \"Channels / Platform / Collecting package metadata / Solving environment\""
    echo "       conda works out versions that fit together. This can take a while"
    echo "       and may look frozen - please wait."
    echo "    b. \"Downloading and Extracting Packages\" - about 300-500 MB, with progress"
    echo "       bars. Only the largest packages are listed, the rest show as"
    echo "       \"more hidden\"; all of them are downloaded."
    echo "    c. \"Preparing / Verifying / Executing transaction\" - packages are copied"
    echo "       into place. This can take a while without visible progress."
    echo "    d. \"Installing pip dependencies\" - PyJulia is installed with pip."
    echo
    echo "  Starting conda..."
    echo
    "$CONDA" env create -n "$ENV_NAME" -f "$ENV_FILE" --yes \
        || fail "Could not install the Python packages. See the messages above. Often a network problem: run install.command again - it continues where it stopped."
fi
echo
echo "  Packages installed in:"
echo "    $ROOT/envs/$ENV_NAME"
echo
echo "  Removing downloaded package archives that are no longer needed..."
"$CONDA" clean --all --yes 2>/dev/null | grep "Will remove" | sed 's/^Will remove/    Removed/'
done_step

# ======================================================================
#  Step 3: check the installation
# ======================================================================
step 3 "Check the installation"
echo "  Starting the new Python and loading every package PESdata uses."
echo "  The first start takes a little longer than later ones."
echo
# shellcheck disable=SC1091
source "$ROOT/bin/activate" "$ROOT/envs/$ENV_NAME" || fail "Could not activate the PESdata environment."
if [ -f "$CHECK_SCRIPT" ]; then
    python -W ignore "$CHECK_SCRIPT" "$APP_DIR" \
        || fail "The check found a problem - see the list above. Run install.command again. If the problem stays, send a screenshot of this window to the PESdata developers."
else
    echo "  check_install.py not found - skipping the detailed check."
fi
PY_VERSION="$(python --version 2>&1)"
done_step

# ======================================================================
#  Step 4: launcher and PESdata.app
# ======================================================================
step 4 "Create PESdata.app"

cat > "$LAUNCHER" <<EOF
#!/bin/bash
# Generated by install.command - run install.command again if PESdata stops starting.
printf '\\033]0;PESdata console - keep this window open while PESdata is running\\007'
cd "\$(dirname "\$0")" || exit 1
if [ ! -x "$ROOT/envs/$ENV_NAME/bin/python" ]; then
    echo "PESdata is not installed yet. Please run install.command first."
    read -r -p "Press Enter to close this window..." _
    exit 1
fi
source "$ROOT/bin/activate" "$ROOT/envs/$ENV_NAME"
# PESdata uses IPython to switch plot windows, so start it through IPython.
python -m IPython --no-banner --no-confirm-exit "PESdata_GUI.py"
status=\$?
if [ \$status -ne 0 ]; then
    echo
    echo "PESdata closed with an error. See the messages above."
    read -r -p "Press Enter to close this window..." _
fi
exit \$status
EOF
chmod +x "$LAUNCHER"
echo "  Created launcher script:"
echo "    $LAUNCHER"
echo

# PESdata.app opens "Start PESdata.command" in Terminal, so the console with
# progress messages and errors stays visible (like on Windows).
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>PESdata</string>
    <key>CFBundleDisplayName</key>
    <string>PESdata</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.potorocd.pesdata.launcher</string>
    <key>CFBundleVersion</key>
    <string>1.0</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>PESdata</string>
    <key>CFBundleIconFile</key>
    <string>PESdata</string>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
</dict>
</plist>
EOF

# %q quotes the path safely for the script below, whatever characters it contains
LAUNCHER_Q="$(printf '%q' "$LAUNCHER")"
cat > "$APP_BUNDLE/Contents/MacOS/PESdata" <<EOF
#!/bin/bash
LAUNCHER=$LAUNCHER_Q
if [ ! -f "\$LAUNCHER" ]; then
    osascript -e 'display alert "PESdata cannot be found" message "The PESdata folder was moved or deleted. Please run install.command again from the PESdata folder." as warning'
    exit 1
fi
open -a Terminal "\$LAUNCHER"
EOF
chmod +x "$APP_BUNDLE/Contents/MacOS/PESdata"

if [ -f "$QI_DIR/PESdata.icns" ]; then
    cp "$QI_DIR/PESdata.icns" "$APP_BUNDLE/Contents/Resources/PESdata.icns"
fi
touch "$APP_BUNDLE"   # makes Finder pick up the icon
echo "  Created PESdata.app:"
echo "    $APP_BUNDLE"
done_step

# ======================================================================
#  Summary
# ======================================================================
echo
echo "  Measuring the disk space used - a few seconds..."
USED="$(du -sh "$ROOT/" 2>/dev/null | cut -f1)"

echo
echo " =============================================================="
echo "  Done! PESdata is installed.  Total time: $(duration "$SECONDS")"
echo " =============================================================="
echo "  Start PESdata:   Applications folder, Launchpad or Spotlight"
echo "                   (\"PESdata\"). Tip: drag PESdata.app into the Dock."
echo "  Python:          $PY_VERSION in $ROOT/envs/$ENV_NAME"
echo "  Disk space used: ${USED:-?} in $ROOT"
echo "  Update:          replace the PESdata files and run install.command again"
echo "  Uninstall:       packages/quick_install/Mac/uninstall.command"
echo
echo "  A Terminal window opens together with PESdata. Keep it open:"
echo "  it shows progress messages and any errors."
echo " =============================================================="
echo
# Show the app in Finder so the user can drag it to the Dock.
command -v open >/dev/null && open -R "$APP_BUNDLE"
read -r -p " Press Enter to close this window..." _
exit 0
