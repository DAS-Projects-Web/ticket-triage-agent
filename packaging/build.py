"""Build the portable app for the current OS with PyInstaller.

    pip install pyinstaller
    python packaging/build.py

Output: dist/TicketTriage.exe (Windows) or dist/TicketTriage/ (Linux; wrap with packaging/appimage.sh).
"""
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEP = os.pathsep  # PyInstaller's --add-data uses ';' on Windows and ':' elsewhere

data = [("data/kb", "data/kb"), ("data/tickets", "data/tickets"), ("src/ui.html", "src")]
args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "TicketTriage",
        "--paths", "src", "--distpath", "dist", "--workpath", "build"]
for src, dest in data:
    args += ["--add-data", f"{src}{SEP}{dest}"]

if platform.system() == "Windows":
    args += ["--onefile", "--icon", "packaging/icon.ico"]   # one portable .exe
else:
    args += ["--onedir"]                                    # folder that appimage.sh turns into an AppImage
args.append("src/app.py")

print(" ".join(args))
subprocess.run(args, cwd=ROOT, check=True)
