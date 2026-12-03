# PESdata quick install

One-click installers for people who don't use Python. Pick the folder for your system:

| System  | Install                     | Remove                        |
|---------|-----------------------------|-------------------------------|
| Windows | `Windows/install.bat`       | `Windows/uninstall.bat`       |
| macOS   | `Mac/install.command`       | `Mac/uninstall.command`       |
| Linux   | `Linux/install.sh`          | `Linux/uninstall.sh`          |

> [!IMPORTANT]
> Move the PESdata folder to its permanent location before installing: the launchers point to this folder. If you move or rename it later, run the installer again.

> [!NOTE]
> Installation takes **from a few minutes to about half an hour**, depending on the computer and internet speed; keep the installer window open.

Step-by-step instructions are in the main [README](../../README.md#quick-installation-no-programming-needed).

## What the installers do
1. Install a private Miniforge (Python + conda), used only by PESdata:
   `%LOCALAPPDATA%\PESdata-conda` (or `C:\PESdata-conda`) on Windows, `~/.pesdata-conda` on macOS and Linux.
2. Create the `pesdata` environment from `environment.yml`, then remove the downloaded package archives (~0.5 GB).
3. Check the installation with `check_install.py`: loads every package, lists versions, loads the PESdata code and reports whether Julia mode is available.
4. Create a launcher in the main PESdata folder (`Start PESdata.bat` / `.command` / `.sh`) plus
   - Windows: `PESdata.exe` (compiled locally from `Windows/launcher.cs` with the C# compiler built into Windows) and a desktop shortcut,
   - macOS: `PESdata.app` in `~/Applications`,
   - Linux: a "PESdata" entry in the application menu.

PESdata is started through IPython because the app switches matplotlib backends with IPython magics.

## Files
- `environment.yml` – packages for all systems (shared)
- `check_install.py` – installation check, run by all three installers (shared)
- `PESdata.ico`, `PESdata.icns`, `PESdata.png` – app icon for Windows, macOS and Linux
- `Windows/launcher.cs` – source of `PESdata.exe`

The scripts locate the main PESdata folder three levels up, so keep this folder at `packages/quick_install`.
