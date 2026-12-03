# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for SubGen (Windows onedir build)."""

import os

here = os.path.abspath(os.path.dirname(SPEC))

block_cipher = None

a = Analysis(
    ["gui.py"],
    pathex=[here],
    binaries=[],
    # PyInstaller's sv_ttk hook collects its Tcl themes automatically.
    datas=[],
    hiddenimports=[
        # app modules (imported dynamically in frozen mode)
        "subgen",
        "translate_srt",
        "translate",
        "ollama_client",
        "srt_utils",
        # heavy runtime dependencies
        "whisper",
        "whisper.transcribe",
        "whisper.tokenizer",
        "torch",
        "tqdm",
        "numba",
        "tiktoken",
        "sv_ttk",
        # tkinter submodules used by the GUI
        "tkinter.filedialog",
        "tkinter.messagebox",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SubGen",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="SubGen",
)
