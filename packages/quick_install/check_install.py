"""Check a PESdata installation.

Run by the quick-install scripts with the PESdata environment active:
    python check_install.py <main PESdata folder>

Loads every package PESdata uses, prints its version, tries to load the
PESdata code itself, reports whether Julia-enabled mode is available and
stores the installed GitHub version for automatic updates.
Exit code 1 if anything PESdata needs is missing.
"""
import importlib
import json
import os
import platform
import sys
import time
import warnings

# Quiet, display-free imports
os.environ.setdefault("KIVY_NO_CONSOLELOG", "1")
os.environ.setdefault("KIVY_NO_ARGS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

# (module, name shown, what PESdata uses it for)
REQUIRED = [
    ("kivy", "Kivy", "graphical interface"),
    ("IPython", "IPython", "starts PESdata, switches plot windows"),
    ("numpy", "NumPy", "numerical arrays"),
    ("scipy", "SciPy", "filters, special functions, netCDF files"),
    ("pandas", "pandas", "reading tables and parquet files"),
    ("xarray", "xarray", "labelled data arrays"),
    ("h5py", "h5py", "HDF5 and MATLAB .mat files"),
    ("matplotlib", "matplotlib", "plots"),
    ("PIL", "Pillow", "images"),
    ("yaml", "PyYAML", "metadata files"),
    ("lmfit", "lmfit", "peak fitting"),
]
OPTIONAL = [
    ("fastparquet", "fastparquet", "parquet files (WESPE, Momentum Microscope)"),
    ("igor2", "igor2", "Igor .ibw files (Igor Binary Wave module)"),
    ("netCDF4", "netCDF4", "faster netCDF reading"),
    ("julia", "PyJulia", "Julia-enabled mode (needs Julia, see README)"),
]


def check(modules, label_missing):
    ok = True
    for module, name, purpose in modules:
        t0 = time.time()
        try:
            m = importlib.import_module(module)
            version = str(getattr(m, "__version__", "")) or "installed"
            status = "OK"
        except Exception as e:  # report every kind of failure, not only ImportError
            version = type(e).__name__
            status = label_missing
            ok = False
        print(f"    {status:<8} {name:<12} {version:<12} {purpose}"
              + (f"  ({time.time() - t0:.1f} s)" if time.time() - t0 > 2 else ""),
              flush=True)
    return ok


def main():
    app_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()

    print(f"    Python       {platform.python_version()}  ({sys.executable})")
    print(f"    System       {platform.system()} {platform.release()}, {platform.machine()}")
    print()
    print("    Required packages:", flush=True)
    required_ok = check(REQUIRED, "MISSING")

    print()
    print("    Optional packages:", flush=True)
    check(OPTIONAL, "absent")

    try:
        from matplotlib.backends.qt_compat import QT_API
        print(f"    OK       Qt for plot windows: {QT_API}")
    except Exception as e:
        print(f"    MISSING  Qt for plot windows ({type(e).__name__})")
        required_ok = False

    print()
    print("    PESdata code:", flush=True)
    sys.path.insert(0, app_dir)
    cwd = os.getcwd()
    try:
        os.chdir(app_dir)
        importlib.import_module("packages.PESdata_OOP")
        print(f"    OK       packages/PESdata_OOP.py loads  ({app_dir})")
    except Exception as e:
        print(f"    ERROR    packages/PESdata_OOP.py does not load: {type(e).__name__}: {e}")
        required_ok = False
    finally:
        os.chdir(cwd)

    # Julia-enabled mode: PyJulia installed and the Julia path in config.json exists?
    jpath = None
    try:
        with open(os.path.join(app_dir, "packages", "config.json")) as f:
            jpath = json.load(f).get("jpath")
    except Exception:
        pass
    print()
    if jpath and os.path.isfile(jpath):
        print(f"    Julia found at {jpath}: Julia-enabled mode will be tried.")
    else:
        print("    Julia is not set up: PESdata will run in All-Python mode, with all")
        print("    features. (Optional: Julia speeds up processing of large datasets;")
        print("     see 'Setting up Julia-enabled mode' in the README.)")

    print()
    print("    PESdata version:", flush=True)
    try:
        sys.path.insert(0, os.path.join(app_dir, "packages"))
        import updater
        found = updater.record_installed(app_dir)
        if found is None:
            print("    The PESdata files differ from the recent GitHub versions;")
            print("    PESdata will offer the latest version at its first start.")
        else:
            print(f"    GitHub commit {found[0][:7]} (stored for automatic updates)")
    except Exception as e:
        print(f"    Not checked ({type(e).__name__}): PESdata checks for updates")
        print("    when it starts.")

    print()
    if required_ok:
        print("    Result: everything PESdata needs is installed and working.")
        return 0
    print("    Result: something PESdata needs is missing or broken (see above).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
