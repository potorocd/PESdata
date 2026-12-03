#!/bin/bash
# ======================================================================
#  PESdata uninstaller for Linux
#
#  Usage: double-click, or in a terminal:   bash uninstall.sh
#
#  Removes what install.sh created:
#    - the private Python installation (~/.pesdata-conda)
#    - the "PESdata" entry in your application menu
#    - "Start PESdata.sh" in the main PESdata folder
#
#  It does NOT delete the PESdata folder, your settings
#  (packages/config.json), or any of your data and output files.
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

APP_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"  # main PESdata folder
ROOT="$HOME/.pesdata-conda"
LAUNCHER="$APP_DIR/Start PESdata.sh"
DESKTOP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_FILE="$DESKTOP_DIR/pesdata.desktop"
TOTAL_STEPS=3
PROBLEMS=0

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
# Number of processes whose program lives in the private Python folder
running_count() {
    local n=0 p exe
    for p in /proc/[0-9]*; do
        exe="$(readlink "$p/exe" 2>/dev/null)" || continue
        case "$exe" in "$ROOT"/*) n=$((n + 1)) ;; esac
    done
    echo "$n"
}
remove_file() {  # $1 = path, $2 = description
    if [ ! -e "$1" ]; then
        echo "  $2: not found - nothing to do."
    elif rm -f "$1" && [ ! -e "$1" ]; then
        echo "  Removed $2:"
        echo "    $1"
    else
        echo "  [!] Could not remove $2:"
        echo "      $1"
        PROBLEMS=$((PROBLEMS + 1))
    fi
}

echo
echo " =============================================================="
echo "  PESdata uninstaller"
echo " =============================================================="
echo "  Started:         $(date '+%Y-%m-%d %H:%M:%S')"
echo "  PESdata folder:  $APP_DIR"
echo
echo "  Looking for what install.sh created..."
echo

# ---------------------------------------------------------------- inventory
FOUND_ROOT=""; FOUND_MENU=""; SIZE="?"
if [ -d "$ROOT/conda-meta" ]; then
    FOUND_ROOT=1
    SIZE="$(du -sh "$ROOT/" 2>/dev/null | cut -f1)"
fi
grep -q "X-PESdata-Launcher=true" "$DESKTOP_FILE" 2>/dev/null && FOUND_MENU=1

echo "  Will be removed:"
if [ -n "$FOUND_ROOT" ]; then echo "    [x] Private Python - $SIZE:  $ROOT"
else                          echo "    [ ] Private Python:          not found"; fi
if [ -n "$FOUND_MENU" ];  then echo "    [x] Menu entry:              $DESKTOP_FILE"
else                          echo "    [ ] Menu entry:              not found"; fi
if [ -e "$LAUNCHER" ];    then echo "    [x] Launcher script:         $LAUNCHER"
else                          echo "    [ ] Launcher script:         not found"; fi
echo
echo "  Will be kept:"
echo "    - the PESdata folder with the program code"
echo "    - your settings in packages/config.json"
echo "    - all your data and the results PESdata saved"
echo

if [ -z "$FOUND_ROOT" ] && [ -z "$FOUND_MENU" ] && [ ! -e "$LAUNCHER" ]; then
    echo "  Nothing to remove - PESdata is not installed for this user."
    echo
    pause_if_double_clicked
    exit 0
fi

# Is PESdata still running from the private Python?
while [ -n "$FOUND_ROOT" ] && [ "$(running_count)" -gt 0 ]; do
    echo "  [!] PESdata - or another program from its Python - is still running."
    echo "      Its files cannot be deleted while it runs. Please close PESdata"
    read -r -p "      and its terminal window now, then press Enter to continue..." _
    echo
done

read -r -p "  Uninstall PESdata? Type Y and press Enter: " ANSWER
if [ "$ANSWER" != "Y" ] && [ "$ANSWER" != "y" ]; then
    echo
    echo "  Cancelled - nothing was changed."
    echo
    pause_if_double_clicked
    exit 0
fi
SECONDS=0

# ======================================================================
#  Step 1: private Python
# ======================================================================
step 1 "Remove the private Python installation"
if [ -z "$FOUND_ROOT" ]; then
    echo "  No private Python found - nothing to do."
else
    echo "  Deleting $ROOT"
    echo "  $SIZE, tens of thousands of files - this can take a few minutes..."
    rm -rf "$ROOT"
    if [ -e "$ROOT" ]; then
        echo "  [!] Some files in $ROOT could not be removed."
        echo "      Close PESdata and run uninstall.sh again."
        PROBLEMS=$((PROBLEMS + 1))
    else
        echo "  Removed."
    fi
fi
done_step

# ======================================================================
#  Step 2: application menu entry
# ======================================================================
step 2 "Remove the application menu entry"
if [ -n "$FOUND_MENU" ]; then
    remove_file "$DESKTOP_FILE" "menu entry \"PESdata\""
    command -v update-desktop-database >/dev/null && update-desktop-database "$DESKTOP_DIR" >/dev/null 2>&1
elif [ -e "$DESKTOP_FILE" ]; then
    echo "  $DESKTOP_FILE was not made by install.sh - left untouched."
else
    echo "  Menu entry: not found - nothing to do."
fi
done_step

# ======================================================================
#  Step 3: launcher script
# ======================================================================
step 3 "Remove the launcher script"
remove_file "$LAUNCHER" "Start PESdata.sh"
done_step

# ======================================================================
#  Summary
# ======================================================================
echo
echo " =============================================================="
if [ "$PROBLEMS" -eq 0 ]; then
    echo "  Done! PESdata has been uninstalled.  Time: $(duration "$SECONDS")"
else
    echo "  Finished with $PROBLEMS problem(s) - see [!] above.  Time: $(duration "$SECONDS")"
fi
echo " =============================================================="
[ -n "$FOUND_ROOT" ] && echo "  Disk space freed: about $SIZE"
echo
echo "  Kept: the PESdata folder, your settings and your data:"
echo "    $APP_DIR"
echo "  You can delete this folder yourself if you no longer need it -"
echo "  but check first that it contains none of your data."
echo
echo "  Also kept - small settings folders in your home folder that other"
echo "  Python programs may share: ~/.kivy, ~/.ipython, ~/.config/matplotlib"
echo "  and ~/.cache/matplotlib. They are a few MB at most and can be"
echo "  deleted by hand if unused."
if [ "$PROBLEMS" -ne 0 ]; then
    echo
    echo "  To retry, close all PESdata windows and run uninstall.sh again."
fi
echo " =============================================================="
echo
pause_if_double_clicked
exit 0
