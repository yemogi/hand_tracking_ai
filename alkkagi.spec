# PyInstaller build settings for the Windows release. Build with build.ps1.
from PyInstaller.utils.hooks import collect_all

# Only the assets the game loads; the reference pictures in assets/ stay out of the release.
ASSET_FILES = [
    "alkkagi-controls-gesture.png",
    "alkkagi-game-table.png",
    "alkkagi-intro-background.png",
    "alkkagi-power-impact.png",
    "alkkagi-speed-trail.png",
    "alkkagi_bg.png",
    "ht_game2.png",
]
datas = [(f"assets/{name}", "assets") for name in ASSET_FILES]
datas.append(("assets/models/hand_landmarker.task", "assets/models"))

# mediapipe loads its native library and graph files at run time, which import analysis can't see.
mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")

a = Analysis(
    ["src/main.py"],
    pathex=["src"],
    binaries=mp_binaries,
    datas=datas + mp_datas,
    hiddenimports=mp_hidden,
    excludes=["tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Alkkagi",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Alkkagi", upx=False)
