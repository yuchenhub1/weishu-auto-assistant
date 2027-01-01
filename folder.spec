# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6 onedir build. Keep the entire output folder together."""
from pathlib import Path

root = Path(SPECPATH).resolve()
app_name = '卫戍自动倒转助手'

a = Analysis(
    [str(root / 'auto_clicker.py')],
    pathex=[str(root)],
    binaries=[],
    datas=[(str(root / 'assets'), 'assets')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'IPython', 'pandas', 'scipy', 'pytest', 'torch', 'setuptools', 'PIL.ImageQt'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=app_name,
    contents_directory='_internal',
    icon=[str(root / 'assets' / 'icon.ico')],
    debug=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    name=app_name,
    strip=False,
    upx=False,
)
