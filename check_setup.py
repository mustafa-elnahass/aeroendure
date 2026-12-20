# -*- coding: utf-8 -*-
"""
AeroEndure setup checker (v2)
=============================
Run this FIRST if the GUI does not open. It diagnoses your machine in
seconds and tells you exactly what is missing and what command fixes it.

Usage:  python check_setup.py        (or:  py check_setup.py  on Windows)
"""
import platform
import sys

OK = "[ OK ]"
BAD = "[FAIL]"
WARN = "[WARN]"
py = "py" if platform.system() == "Windows" else "python3"

problems = []

print("=" * 62)
print("AeroEndure setup checker (v2)")
print("=" * 62)

# 1 ---------------------------------------------------------- Python
v = sys.version_info
if v >= (3, 9):
    print(f"{OK} Python {v.major}.{v.minor}.{v.micro} ({platform.system()})")
else:
    print(f"{BAD} Python {v.major}.{v.minor} is too old — need 3.9+")
    problems.append("Install Python 3.9 or newer from python.org")

# 2 ------------------------------------------------------- libraries
for mod, pipname in [("numpy", "numpy"), ("pandas", "pandas"),
                     ("scipy", "scipy"), ("matplotlib", "matplotlib"),
                     ("PIL", "Pillow")]:
    try:
        m = __import__(mod)
        print(f"{OK} {mod:11s} v{getattr(m, '__version__', '?')}")
    except ImportError:
        print(f"{BAD} {mod:11s} NOT INSTALLED")
        problems.append(f"run:  {py} -m pip install {pipname}")

# 3 --------------------------------------------------------- tkinter
try:
    import tkinter as tk
    print(f"{OK} tkinter import")
    try:
        root = tk.Tk()
        root.withdraw()
        root.update()
        root.destroy()
        print(f"{OK} tkinter can create windows")
    except Exception as e:
        print(f"{WARN} tkinter window failed: {type(e).__name__}: {e}")
        print("      -> If you are on a server/SSH without a screen this is")
        print("         expected. On a normal laptop this should not happen.")
        problems.append("GUI window could not be created — are you on a "
                        "machine with a display? If SSH, run locally instead.")
except ImportError:
    print(f"{BAD} tkinter NOT AVAILABLE — your Python was installed without Tk")
    problems.append("Reinstall Python from python.org (Windows/macOS include "
                    "Tk automatically). On Linux: sudo apt install python3-tk")

# 4 ------------------------------------------------------- the package
try:
    import aeroendure
    from aeroendure import (environment, mission, vehicles, energy,   # noqa
                            optimizer, framework, registry)           # noqa
    import aeroendure.repro                                            # noqa
    import aeroendure.gui_repro                                         # noqa
    import aeroendure.paper_environments                                # noqa
    import aeroendure.paper_planners                                    # noqa
    import aeroendure.paper_vehicles                                    # noqa
    import aeroendure.paper_estimators                                  # noqa
    print(f"{OK} aeroendure package v{aeroendure.__version__} imports "
          "(all modules present)")
    integrations = registry.available_integrations()
    optional = [k for k, val in integrations.items() if val["installed"]]
    if optional:
        print(f"{OK} optional integrations found: {', '.join(optional)}")
except Exception as e:
    print(f"{BAD} aeroendure package failed: {type(e).__name__}: {e}")
    problems.append("Install the package next to this folder:  "
                    f"{py} -m pip install -e .   "
                    "(or run check_setup.py from inside the AeroEndure_v2 folder)")

# 5 ------------------------------------------------------- verdict
print("=" * 62)
if problems:
    print("SETUP INCOMPLETE. Fix these, in order:")
    for i, p in enumerate(problems, 1):
        print(f"  {i}. {p}")
    print("\nOne-line fix for missing libraries:")
    print(f"  {py} -m pip install numpy pandas scipy matplotlib")
else:
    print("ALL CHECKS PASSED. Now run the GUI with:")
    print(f"  {py} -m aeroendure.gui")
print("=" * 62)
