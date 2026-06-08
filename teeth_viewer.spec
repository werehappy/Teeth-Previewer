# teeth_viewer.spec  —  run:  pyinstaller teeth_viewer.spec

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

a = Analysis(
    ['teeth_viewer.py'],
    pathex=[],
    binaries=[],
    datas=(
        collect_data_files('plotly') +
        collect_data_files('pydicom') +
        collect_data_files('nibabel') +
        collect_data_files('skimage')
    ),
    hiddenimports=[
        'scipy.ndimage', 'scipy.ndimage._filters',
        'scipy.ndimage._interpolation', 'scipy._lib.messagestream',
        'scipy.special._ufuncs_cxx',
        'skimage.measure', 'skimage.measure._marching_cubes_lewiner',
        'skimage._shared', 'skimage._shared.utils',
        'nibabel', 'nibabel.nifti1', 'nibabel.nifti2',
        'psutil',
        'pydicom',
        'pydicom.encoders',
        'pydicom.data',
        'plotly', 'plotly.graph_objects', 'plotly.io',
        'plotly.io._renderers', 'plotly.io._html',
        'matplotlib.backends.backend_tkagg',
        'matplotlib.backends._backend_tk',
        'pkg_resources.py2_warn',
    ],
    hookspath=[],
    collect_submodules_list=['tkinterweb'],
    runtime_hooks=[],
    excludes=[
        'IPython', 'jupyter', 'notebook', 'ipywidgets',
        'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'wx',
        'tensorflow', 'torch', 'pandas', 'statsmodels',
        'sympy', 'cv2',
    ],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name='TeethViewer',
    debug=False,
    strip=False,
    upx=True,
    console=False,       # no black terminal window
    # icon='teeth_icon.ico',
)

coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=True, upx_exclude=[],
    name='TeethViewer',
)
