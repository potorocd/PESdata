#!/bin/bash
# ======================================================================
#  PESdata uninstaller for macOS
#
#  Removes what install.command created:
#    - the private Python installation (~/.pesdata-conda)
#    - PESdata.app in ~/Applications
#    - "Start PESdata.command" in the main PESdata folder
#
#  It does NOT delete the PESdata folder, your settings
#  (packages/config.json), or any of your data and output files.
# ======================================================================

APP_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"  # main PESdata folder
ROOT="$HOME/.pesdata-conda"
LAUNCHER="$APP_DIR/Start PESdata.command"
APP_BUNDLE="$HOME/Applications/PESdata.app"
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
    # (pgrep cannot match the full program path on macOS, so use ps)
    # shellcheck disable=SC2009
    ps -axo comm= 2>/dev/null | grep -c "^$ROOT/"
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
finish() {
    echo
    read -r -p " Press Enter to close this window..." _
    exit 0
}

echo
echo " =============================================================="
echo "  PESdata uninstaller"
echo " =============================================================="
echo "  Started:         $(date '+%Y-%m-%d %H:%M:%S')"
echo "  PESdata folder:  $APP_DIR"
echo
echo "  Looking for what install.command created..."
echo

# ---------------------------------------------------------------- inventory
FOUND_ROOT=""; FOUND_APP=""; SIZE="?"
if [ -d "$ROOT/conda-meta" ]; then
    FOUND_ROOT=1
    SIZE="$(du -sh "$ROOT/" 2>/dev/null | cut -f1)"
fi
grep -q "io.github.potorocd.pesdata.launcher" "$APP_BUNDLE/Contents/Info.plist" 2>/dev/null && FOUND_APP=1

echo "  Will be removed:"
if [ -n "$FOUND_ROOT" ]; then echo "    [x] Private Python - $SIZE:  $ROOT"
else                          echo "    [ ] Private Python:          not found"; fi
if [ -n "$FOUND_APP" ];   then echo "    [x] PESdata.app:             $APP_BUNDLE"
else                          echo "    [ ] PESdata.app:             not found"; fi
if [ -e "$LAUNCHER" ];    then echo "    [x] Launcher script:         $LAUNCHER"
else                          echo "    [ ] Launcher script:         not found"; fi
echo
echo "  Will be kept:"
echo "    - the PESdata folder with the program code"
echo "    - your settings in packages/config.json"
echo "    - all your data and the results PESdata saved"
echo

if [ -z "$FOUND_ROOT" ] && [ -z "$FOUND_APP" ] && [ ! -e "$LAUNCHER" ]; then
    echo "  Nothing to remove - PESdata is not installed for this user."
    finish
fi

# Is PESdata still running from the private Python?
while [ -n "$FOUND_ROOT" ] && [ "$(running_count)" -gt 0 ]; do
    echo "  [!] PESdata - or another program from its Python - is still running."
    echo "      Its files cannot be deleted while it runs. Please close PESdata"
    read -r -p "      and its Terminal window now, then press Enter to continue..." _
    echo
done

read -r -p "  Uninstall PESdata? Type Y and press Enter: " ANSWER
if [ "$ANSWER" != "Y" ] && [ "$ANSWER" != "y" ]; then
    echo
    echo "  Cancelled - nothing was changed."
    finish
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
        echo "      Close PESdata and run uninstall.command again."
        PROBLEMS=$((PROBLEMS + 1))
    else
        echo "  Removed."
    fi
fi
done_step

# ======================================================================
#  Step 2: PESdata.app
# ======================================================================
step 2 "Remove PESdata.app"
if [ -n "$FOUND_APP" ]; then
    rm -rf "$APP_BUNDLE"
    if [ -e "$APP_BUNDLE" ]; then
        echo "  [!] Could not remove $APP_BUNDLE"
        PROBLEMS=$((PROBLEMS + 1))
    else
        echo "  Removed PESdata.app:"
        echo "    $APP_BUNDLE"
    fi
elif [ -e "$APP_BUNDLE" ]; then
    echo "  $APP_BUNDLE was not made by install.command - left untouched."
else
    echo "  PESdata.app: not found - nothing to do."
fi
done_step

# ======================================================================
#  Step 3: launcher script
# ======================================================================
step 3 "Remove the launcher script"
remove_file "$LAUNCHER" "Start PESdata.command"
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
echo "  If you added PESdata to the Dock, drag its icon out of the Dock."
echo
echo "  Kept: the PESdata folder, your settings and your data:"
echo "    $APP_DIR"
echo "  You can delete this folder yourself if you no longer need it -"
echo "  but check first that it contains none of your data."
echo
echo "  Also kept - small settings folders in your home folder that other"
echo "  Python programs may share: ~/.kivy, ~/.ipython and ~/.matplotlib."
echo "  They are a few MB at most and can be deleted by hand if unused."
if [ "$PROBLEMS" -ne 0 ]; then
    echo
    echo "  To retry, close all PESdata windows and run uninstall.command again."
fi
echo " =============================================================="
finish
