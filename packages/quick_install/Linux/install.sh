#!/bin/bash
# ======================================================================
#  PESdata one-click installer for Linux
#
#  Usage: double-click, or in a terminal:   bash install.sh
#
#  What it does:
#    1. Installs a private copy of Miniforge (Python + conda) in
#       ~/.pesdata-conda that is used only by PESdata. It does not touch
#       Anaconda, the system Python or any other Python you may have.
#    2. Creates the "pesdata" environment from environment.yml.
#    3. Checks the installation with check_install.py.
#    4. Creates "Start PESdata.sh" in the main PESdata folder and a
#       "PESdata" entry in your application menu.
#  To remove PESdata again, run uninstall.sh.
#
#  Location: PESdata/packages/quick_install/Linux/install.sh
#  (environment.yml, check_install.py and the icon are in
#  packages/quick_install).
#
#  Run it again at any time to repair or update the installation.
#  Requirements: 64-bit Linux (x86_64 or ARM64), internet connection,
#  about 3 GB free disk space. Administrator (sudo) rights are NOT required.
# ======================================================================

# ----------------------------------------------------------------------
#  Double-click support: a file manager may start this script without a
#  terminal, so nothing would be visible. In that case reopen it in a
#  terminal window (the user's default terminal first).
# ----------------------------------------------------------------------
if [ -z "$PESDATA_IN_TERMINAL" ] && ! [ -t 0 ] && ! [ -t 1 ] && { [ -n "$DISPLAY" ] || [ -n "$WAYLAND_DISPLAY" ]; }; then
    export PESDATA_IN_TERMINAL=1
    self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
    command -v xdg-terminal-exec >/dev/null && exec xdg-terminal-exec bash "$self"
    command -v x-terminal-emulator >/dev/null && exec x-terminal-emulator -e bash "$self"
    command -v ptyxis >/dev/null && exec ptyxis -- bash "$self"
    command -v gnome-terminal >/dev/null && exec gnome-terminal -- bash "$self"
    command -v konsole >/dev/null && exec konsole -e bash "$self"
    command -v xfce4-terminal >/dev/null && exec xfce4-terminal -x bash "$self"
    command -v mate-terminal >/dev/null && exec mate-terminal -x bash "$self"
    command -v kitty >/dev/null && exec kitty bash "$self"
    command -v alacritty >/dev/null && exec alacritty -e bash "$self"
    command -v xterm >/dev/null && exec xterm -e bash "$self"
    msg="No terminal program found. Please open a terminal and run: bash \"$self\""
    command -v zenity >/dev/null && zenity --error --text="$msg" 2>/dev/null
    command -v kdialog >/dev/null && kdialog --error "$msg" 2>/dev/null
    command -v notify-send >/dev/null && notify-send "PESdata" "$msg" 2>/dev/null
    exit 1
fi
# Keep a terminal window that was opened by double-click visible at the end
pause_if_double_clicked() {
    [ -n "$PESDATA_IN_TERMINAL" ] && read -r -p " Press Enter to close this window..." _
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
QI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"         # packages/quick_install
APP_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"  # main PESdata folder
ENV_FILE="$QI_DIR/environment.yml"
CHECK_SCRIPT="$QI_DIR/check_install.py"
ENV_NAME="pesdata"
ROOT="$HOME/.pesdata-conda"
CONDA="$ROOT/bin/conda"
LAUNCHER="$APP_DIR/Start PESdata.sh"
DESKTOP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_FILE="$DESKTOP_DIR/pesdata.desktop"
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
    echo "  Installation did not finish. If you ask for help, please send"
    echo "  the messages shown in this window."
    echo " =============================================================="
    echo
    pause_if_double_clicked
    exit 1
}

# ---------------------------------------------------------------- checks
cd "$APP_DIR" || fail "Could not open the PESdata folder."
[ -f "$APP_DIR/PESdata_GUI.py" ] || fail "PESdata_GUI.py was not found in $APP_DIR. Please unzip the whole PESdata folder first and run install.sh from PESdata/packages/quick_install/Linux inside it."
[ -f "$ENV_FILE" ] || fail "environment.yml was not found in $QI_DIR."
command -v curl >/dev/null || command -v wget >/dev/null \
    || fail "Neither curl nor wget is installed. Please install one of them (e.g. 'sudo apt install curl') and run install.sh again."

# shellcheck disable=SC1091
SYSINFO="$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
SYSINFO="${SYSINFO:-Linux} ($(uname -m))"
FREE_GB="$(df -Pk "$HOME" 2>/dev/null | awk 'NR==2 {print int($4/1024/1024)}')"

echo
echo " =============================================================="
echo "  PESdata installer"
echo " =============================================================="
echo "  Started:           $(date '+%Y-%m-%d %H:%M:%S')"
echo "  System:            $SYSINFO"
echo "  PESdata folder:    $APP_DIR"
echo "  Python goes to:    $ROOT"
echo "  Free disk space:   ${FREE_GB:-?} GB in your home folder - about 3 GB needed"
echo
echo "  The installer runs $TOTAL_STEPS steps:"
echo "    1. Install Miniforge: a private Python used only by PESdata"
echo "    2. Install the Python packages PESdata needs"
echo "    3. Check that everything works"
echo "    4. Create the launcher and the application menu entry"
echo
echo "  [!] Depending on your computer and internet speed, the installation"
echo "      takes from a few minutes to about half an hour. Please do not close"
echo "      this window, even when nothing seems to happen for a while."
echo " =============================================================="

if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt 3 ]; then
    echo
    echo "  [WARNING] Only $FREE_GB GB free - the installation may run out of space."
    read -r -p "  Press Enter to continue anyway, or Ctrl+C to cancel..." _
fi

# ======================================================================
#  Step 1: Miniforge
# ======================================================================
step 1 "Install Miniforge - private Python for PESdata"
if [ -x "$CONDA" ]; then
    echo "  Miniforge is already installed in:"
    echo "    $ROOT"
    echo "  Skipping download. To start completely fresh, run uninstall.sh first."
else
    case "$(uname -m)" in
        x86_64)        ARCH="x86_64" ;;
        aarch64|arm64) ARCH="aarch64" ;;
        *) fail "Unsupported processor type: $(uname -m)" ;;
    esac
    URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$ARCH.sh"
    INSTALLER="${TMPDIR:-/tmp}/Miniforge3-PESdata-$$.sh"

    echo "  Miniforge contains Python and conda, the tool that installs packages."
    echo "  It goes into its own folder and is not added to your PATH or shell"
    echo "  settings, so it cannot interfere with other Python installations."
    echo
    echo "  Downloading the Miniforge installer for $ARCH, about 100 MB, from:"
    echo "    $URL"
    echo
    if command -v curl >/dev/null; then
        curl -L --fail --retry 3 -o "$INSTALLER" "$URL"
    else
        wget -O "$INSTALLER" "$URL"
    fi || fail "Download failed. Check your internet connection or proxy settings."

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
        || fail "Could not install the Python packages. See the messages above. Often a network problem: run install.sh again - it continues where it stopped."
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
        || fail "Could not install the Python packages. See the messages above. Often a network problem: run install.sh again - it continues where it stopped."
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
        || fail "The check found a problem - see the list above. Run install.sh again. If the problem stays, send the messages in this window to the PESdata developers."
else
    echo "  check_install.py not found - skipping the detailed check."
fi
PY_VERSION="$(python --version 2>&1)"
done_step

# ======================================================================
#  Step 4: launcher and application menu entry
# ======================================================================
step 4 "Create the launcher and the application menu entry"

cat > "$LAUNCHER" <<EOF
#!/bin/bash
# Generated by install.sh - run install.sh again if PESdata stops starting.
printf '\\033]0;PESdata console - keep this window open while PESdata is running\\007'
cd "\$(dirname "\$0")" || exit 1
if [ ! -x "$ROOT/envs/$ENV_NAME/bin/python" ]; then
    echo "PESdata is not installed yet. Please run install.sh first."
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

# Desktop entry: quote the path for the Exec key (spaces allowed; escape \ " ` $)
exec_path="$(printf '%s' "$LAUNCHER" | sed -e 's/[\\"`$]/\\\\&/g')"
mkdir -p "$DESKTOP_DIR"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=PESdata
Comment=Photoemission spectroscopy data processing and visualization
Exec=bash "$exec_path"
Path=$APP_DIR
Icon=$QI_DIR/PESdata.png
Terminal=true
Categories=Science;Physics;Education;
X-PESdata-Launcher=true
EOF
chmod +x "$DESKTOP_FILE"
command -v update-desktop-database >/dev/null && update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1
echo "  Created application menu entry \"PESdata\":"
echo "    $DESKTOP_FILE"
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
echo "  Start PESdata:   application menu (search for \"PESdata\"), or"
echo "                   bash \"$LAUNCHER\""
echo "  Python:          $PY_VERSION in $ROOT/envs/$ENV_NAME"
echo "  Disk space used: ${USED:-?} in $ROOT"
echo "  Update:          replace the PESdata files and run install.sh again"
echo "  Uninstall:       bash packages/quick_install/Linux/uninstall.sh"
echo
echo "  A terminal window opens together with PESdata. Keep it open:"
echo "  it shows progress messages and any errors."
echo " =============================================================="
echo
pause_if_double_clicked
exit 0
