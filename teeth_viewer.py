"""
Teeth Segmentation Viewer
=========================
Arrow-key navigation through per-tooth 3D views.
One-click export to 3D Slicer with DCM + pred_mask pre-loaded.

Usage:
    python teeth_viewer.py
    python teeth_viewer.py "C:/path/to/patient_folder"

Requirements:
    pip install nibabel numpy matplotlib plotly scipy scikit-image

Folder structure:
    patient_folder/
        tooth_1/
            mask.nii.gz          <- segmentation mask  (1=Enamel, 2=Dentin, 3=Pulp)
            pred_mask.nii.gz     <- prediction mask for 3D Slicer
            dcm/                 <- DICOM folder for 3D Slicer
        tooth_2/ ...
"""

import os, re, sys, subprocess, threading, tempfile, json, glob
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.ndimage import zoom
from skimage.measure import marching_cubes
import plotly.graph_objects as go
import plotly.io as pio
import webbrowser

# ── Constants ─────────────────────────────────────────────────────────────────

MASK_FILENAME      = 'pred_mask.nii.gz'
PRED_MASK_FILENAME = 'pred_mask.nii.gz'
DCM_FOLDER         = 'dcm'

SLICER_EXE_DEFAULT = r'C:\Users\seoul\AppData\Local\slicer.org\Slicer 5.7.0-2025-01-13\Slicer.exe'

# Config file lives next to the exe (or script) so settings persist across launches
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), 'teeth_viewer_config.json')

def load_config():
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
    except Exception:
        cfg = {}
    # ensure defaults
    cfg.setdefault('mask_filename', MASK_FILENAME)
    return cfg

def save_config(cfg):
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print('Could not save config:', e)

TISSUE_LABELS = {
    1: ('Enamel', '#4CAF50'),
    2: ('Dentin', '#FFC107'),
    3: ('Pulp',   '#F44336'),
}
TISSUE_RGBA = {
    1: (*mcolors.hex2color('#4CAF50'), 0.45),
    2: (*mcolors.hex2color('#FFC107'), 0.45),
    3: (*mcolors.hex2color('#F44336'), 0.55),
}
OPACITY     = {'Enamel': 0.75, 'Dentin': 0.85, 'Pulp': 0.98}
DOWNSAMPLE  = 96
BG_COLOR    = 'rgb(12, 12, 22)'

# Colour scheme
C = {
    'bg':        '#0f0f1a',
    'panel':     '#1a1a2e',
    'card':      '#16213e',
    'border':    '#2a2a4e',
    'text':      '#e0e0f0',
    'muted':     '#778899',
    'enamel':    '#4CAF50',
    'dentin':    '#FFC107',
    'pulp':      '#F44336',
    'btn_nav':   '#2a2a5e',
    'btn_nav_h': '#4040aa',
    'btn_3d':    '#1a5276',
    'btn_3d_h':  '#2980b9',
    'btn_slicer':'#4a235a',
    'btn_slicer_h':'#8e44ad',
    'btn_load':  '#1e4d2b',
    'btn_load_h':'#27ae60',
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def find_tooth_folders(patient_dir, mask_filename=None):
    if mask_filename is None:
        mask_filename = load_config().get('mask_filename', MASK_FILENAME)
    entries = []
    for name in os.listdir(patient_dir):
        m = re.fullmatch(r'tooth_(\d+)', name, re.IGNORECASE)
        if not m:
            continue
        tooth_dir = os.path.join(patient_dir, name)
        mask  = os.path.join(tooth_dir, mask_filename)
        dcm   = os.path.join(tooth_dir, DCM_FOLDER)
        # Accept folder if it has a mask OR a dcm subfolder
        if os.path.isfile(mask) or os.path.isdir(dcm):
            entries.append((int(m.group(1)), tooth_dir))
    return sorted(entries, key=lambda x: x[0])

def load_tooth(tooth_dir, mask_filename=None):
    """Load tooth data. Mask is optional — DCM-only folders are supported."""
    if mask_filename is None:
        mask_filename = load_config().get('mask_filename', MASK_FILENAME)
    mask_path = os.path.join(tooth_dir, mask_filename)
    dcm_path  = os.path.join(tooth_dir, DCM_FOLDER)

    if os.path.isfile(mask_path):
        img    = nib.load(mask_path)
        data   = np.asarray(img.get_fdata(), dtype=np.int32)
        affine = img.affine
        zooms  = img.header.get_zooms()[:3]
        tissues = [name for lbl, (name, _) in TISSUE_LABELS.items()
                   if (data == lbl).any()]
        pred_path = mask_path
    else:
        # No mask — create empty placeholder so app still works
        data   = np.zeros((1, 1, 1), dtype=np.int32)
        affine = np.eye(4)
        zooms  = (1.0, 1.0, 1.0)
        tissues = []
        pred_path = None

    return {
        'data':      data,
        'affine':    affine,
        'zooms':     zooms,
        'tissues':   tissues,
        'mask_path': mask_path if os.path.isfile(mask_path) else None,
        'pred_path': pred_path,
        'dcm_path':  dcm_path  if os.path.isdir(dcm_path)  else None,
        'has_mask':  os.path.isfile(mask_path),
    }

def downsample(data, max_dim=DOWNSAMPLE):
    factors = [min(1.0, max_dim / s) for s in data.shape]
    if all(f == 1.0 for f in factors):
        return data, factors
    return zoom(data, factors, order=0), factors

def build_3d_html(tooth_num, tooth_dir, mask_filename=None):
    """Build Plotly 3D figure for one tooth, return self-contained HTML string."""
    td = load_tooth(tooth_dir, mask_filename=mask_filename)
    if not td.get('has_mask', False):
        return None   # No mask — 3D view not available
    data, affine = td['data'], td['affine']

    vol, factors = downsample(data, DOWNSAMPLE)
    scale = np.diag([1/f for f in factors] + [1.0])
    aff   = affine @ scale

    fig = go.Figure()

    for lbl, (tname, tcolor) in TISSUE_LABELS.items():
        mask = (vol == lbl).astype(np.float32)
        if mask.sum() < 8:
            continue
        try:
            verts, faces, _, _ = marching_cubes(mask, level=0.5, allow_degenerate=False, step_size=2)
        except Exception:
            continue
        ones  = np.ones((len(verts), 1))
        world = (aff @ np.hstack([verts, ones]).T).T[:, :3]
        fig.add_trace(go.Mesh3d(
            x=world[:, 0], y=world[:, 1], z=world[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=tcolor,
            opacity=OPACITY[tname],
            name=tname,
            showlegend=True,
            hovertemplate='<b>Tooth %d · %s</b><extra></extra>' % (tooth_num, tname),
            lighting=dict(ambient=0.45, diffuse=0.85, specular=0.35,
                          roughness=0.45, fresnel=0.1),
            lightposition=dict(x=100, y=200, z=150),
        ))

    fig.update_layout(
        title=dict(
            text='Tooth %d' % tooth_num,
            font=dict(size=15, color='white'), x=0.5),
        scene=dict(
            bgcolor=BG_COLOR,
            xaxis=dict(showbackground=True, backgroundcolor='rgb(20,20,35)',
                       gridcolor='rgb(40,40,60)', title='X'),
            yaxis=dict(showbackground=True, backgroundcolor='rgb(20,20,35)',
                       gridcolor='rgb(40,40,60)', title='Y'),
            zaxis=dict(showbackground=True, backgroundcolor='rgb(20,20,35)',
                       gridcolor='rgb(40,40,60)', title='Z'),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
            aspectmode='data',
        ),
        paper_bgcolor=BG_COLOR,
        font=dict(color='white', size=11),
        legend=dict(
            bgcolor='rgba(20,20,40,0.85)',
            bordercolor='rgba(255,255,255,0.15)', borderwidth=1,
            itemclick='toggle',
            itemdoubleclick='toggleothers',
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=480,
    )

    # Write to temp file so pywebview can load it via file:// URL
    tmp = tempfile.NamedTemporaryFile(
        suffix='.html', prefix='tooth_%d_' % tooth_num,
        delete=False, dir=tempfile.gettempdir())
    tmp.close()
    # Embed plotlyjs fully so it works offline inside the app
    pio.write_html(fig, tmp.name, full_html=True,
                   include_plotlyjs='cdn', auto_open=False,
                   config={'responsive': True})
    return tmp.name

def best_slice(data, axis):
    other  = tuple(i for i in range(3) if i != axis)
    counts = (data != 0).sum(axis=other)
    idx    = np.where(counts)[0]
    return int(idx[len(idx) // 2]) if len(idx) else data.shape[axis] // 2

# ── Splash Screen ─────────────────────────────────────────────────────────────

class SplashScreen(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.overrideredirect(True)   # no title bar
        self.configure(bg='#0f0f1a')

        # Centre on screen
        w, h = 500, 340
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x  = (sw - w) // 2
        y  = (sh - h) // 2
        self.geometry(f'{w}x{h}+{x}+{y}')

        # Border effect via outer frame
        outer = tk.Frame(self, bg='#2a2a4e', padx=2, pady=2)
        outer.pack(fill='both', expand=True)
        inner = tk.Frame(outer, bg='#0f0f1a')
        inner.pack(fill='both', expand=True)

        tk.Label(inner, text='🦷', font=('Segoe UI', 40),
                 bg='#0f0f1a', fg='white').pack(pady=(20, 4))

        tk.Label(inner, text='Teeth Segmentation Viewer',
                 font=('Segoe UI', 16, 'bold'),
                 bg='#0f0f1a', fg='#e0e0f0').pack()

        tk.Label(inner, text='v1.1.2',
                 font=('Segoe UI', 10),
                 bg='#0f0f1a', fg='#4CAF50').pack(pady=(2, 6))

        tk.Label(inner,
                 text='Opens multiple .nii.gz segmentation files,\n'
                      'reducing manual import time into 3D Slicer.',
                 font=('Segoe UI', 8), justify='center',
                 bg='#0f0f1a', fg='#556677').pack(pady=(0, 8))

        self.status_var = tk.StringVar(value='Initialising…')
        tk.Label(inner, textvariable=self.status_var,
                 font=('Segoe UI', 9),
                 bg='#0f0f1a', fg='#778899').pack()

        # Progress bar
        style = ttk.Style(self)
        style.theme_use('default')
        style.configure('Splash.Horizontal.TProgressbar',
                         troughcolor='#1a1a2e',
                         background='#4CAF50',
                         borderwidth=0)
        self.progress = ttk.Progressbar(
            inner, style='Splash.Horizontal.TProgressbar',
            length=340, mode='indeterminate')
        self.progress.pack(pady=(10, 0))
        self.progress.start(12)

        self.lift()
        self.update()

    def set_status(self, msg):
        self.status_var.set(msg)
        self.update()

    def close(self):
        self.progress.stop()
        self.destroy()

# ── DCM loader ───────────────────────────────────────────────────────────────

def load_dcm_volume(dcm_path):
    """Load DICOM series. Returns (volume H×W×Z uint8, affine 4×4) or None."""
    try:
        import pydicom
    except ImportError:
        return None

    files = (
        glob.glob(os.path.join(dcm_path, '**', '*.dcm'), recursive=True) +
        glob.glob(os.path.join(dcm_path, '**', '*.DCM'), recursive=True)
    )
    if not files:
        # Try any file in folder
        files = [os.path.join(dcm_path, f) for f in os.listdir(dcm_path)]

    slices = []
    for f in sorted(files):
        try:
            ds = pydicom.dcmread(f)
            if hasattr(ds, 'pixel_array') and ds.pixel_array is not None:
                slices.append(ds)
        except Exception:
            continue

    if not slices:
        return None

    # Sort by ImagePositionPatient Z, then InstanceNumber
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))

    except Exception:
        try:
            slices.sort(key=lambda s: float(s.InstanceNumber))
        except Exception:
            pass

    vol = np.stack([s.pixel_array for s in slices], axis=-1)  # H, W, Z
    # Window on non-background voxels only so air doesn't skew brightness
    flat = vol.ravel().astype(np.float32)
    nonzero = flat[flat > flat.max() * 0.02]   # exclude near-zero background
    if len(nonzero) > 100:
        vmin = float(np.percentile(nonzero,  2))
        vmax = float(np.percentile(nonzero, 98))
    else:
        vmin, vmax = float(flat.min()), float(flat.max())
    if vmax > vmin:
        vol = np.clip((vol.astype(np.float32) - vmin) / (vmax - vmin) * 255, 0, 255).astype(np.uint8)
    else:
        vol = np.zeros_like(vol, dtype=np.uint8)

    # Build affine from DICOM metadata (NIfTI/RAS convention to match mask)
    try:
        ds0  = slices[0]
        ds1  = slices[1] if len(slices) > 1 else slices[0]
        iop  = [float(x) for x in ds0.ImageOrientationPatient]
        ipp0 = [float(x) for x in ds0.ImagePositionPatient]
        ipp1 = [float(x) for x in ds1.ImagePositionPatient]
        # PixelSpacing[0]=row spacing (Y), PixelSpacing[1]=col spacing (X)
        # Swap to match mask affine convention (mask X = DCM col direction)
        psx  = float(ds0.PixelSpacing[0])   # row spacing -> X direction
        psy  = float(ds0.PixelSpacing[1])   # col spacing -> Y direction

        # Use IPP of first vs LAST slice for accurate spacing
        ipp_last = [float(x) for x in slices[-1].ImagePositionPatient]
        n_slices  = len(slices)
        dz_total  = [(ipp_last[i] - ipp0[i]) for i in range(3)]
        dz_norm   = (dz_total[0]**2 + dz_total[1]**2 + dz_total[2]**2) ** 0.5

        if dz_norm > 1e-6 and n_slices > 1:
            # Per-slice step
            dz = [d / (n_slices - 1) for d in dz_total]
        else:
            # Fall back: cross-product normal × SliceThickness
            F = iop
            normal = [
                F[1]*F[5] - F[2]*F[4],
                F[2]*F[3] - F[0]*F[5],
                F[0]*F[4] - F[1]*F[3],
            ]
            try:
                st = float(ds0.SliceThickness)
            except Exception:
                st = float(ds0.PixelSpacing[0])
            dz = [n * st for n in normal]

        # LPS -> RAS: negate X and Y
        affine = np.array([
            [-iop[0]*psx, -iop[3]*psy, -dz[0], -ipp0[0]],
            [-iop[1]*psx, -iop[4]*psy, -dz[1], -ipp0[1]],
            [ iop[2]*psx,  iop[5]*psy,  dz[2],  ipp0[2]],
            [ 0,           0,           0,       1      ],
        ])
    except Exception as e:
        affine = np.eye(4)

    return vol, affine

def resample_mask_to_dcm(mask_data, mask_affine, dcm_shape, dcm_affine):
    """Resample mask into DCM voxel space using affine transforms."""
    from scipy.ndimage import map_coordinates

    H, W, Z = dcm_shape

    # Grid of DCM voxel indices — use same axis order as mask (x, y, z = col, row, slice)
    ix = np.arange(W, dtype=np.float32)
    iy = np.arange(H, dtype=np.float32)
    iz = np.arange(Z, dtype=np.float32)
    grid_x, grid_y, grid_z = np.meshgrid(ix, iy, iz, indexing='xy')
    n    = H * W * Z
    ones = np.ones(n, dtype=np.float32)

    # DCM voxel → world
    dcm_vox = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel(), ones])
    world   = dcm_affine.astype(np.float32) @ dcm_vox

    # World → mask voxel
    mask_inv = np.linalg.inv(mask_affine.astype(np.float32))
    mask_vox = mask_inv @ world

    coords  = [mask_vox[0], mask_vox[1], mask_vox[2]]
    sampled = map_coordinates(
        mask_data.astype(np.float32), coords,
        order=0, mode='constant', cval=0.0)

    return sampled.reshape(H, W, Z)

# ── Main Application ──────────────────────────────────────────────────────────

class TeethViewerApp(tk.Tk):

    def __init__(self, initial_dir=None):
        super().__init__()
        self.title('Teeth Segmentation Viewer  v1.1.2')
        self.configure(bg=C['bg'])
        self.geometry('1200x820')
        self.minsize(900, 640)
        self.protocol('WM_DELETE_WINDOW', self._on_close)

        # Show splash screen while loading
        self.withdraw()   # hide main window until ready
        splash = SplashScreen(self)
        splash.set_status('Loading configuration…')
        self.update()

        # Load persisted settings
        cfg = load_config()

        # State
        self.patient_dir    = tk.StringVar(value=initial_dir or cfg.get('patient_dir', ''))
        self.mask_fname_var = tk.StringVar(value=cfg.get('mask_filename', MASK_FILENAME))
        self.tooth_entries = []   # [(tooth_num, tooth_dir), ...]
        self.current_idx   = 0   # index into tooth_entries
        self.current_td    = None # loaded tooth dict
        self._3d_cache         = {}   # tooth_num -> html file path
        self._dcm_cache        = {}   # tooth_num -> (vol, affine)
        self._mask_cache       = {}   # tooth_num -> resampled mask array
        self._td_cache         = {}   # tooth_num -> tooth dict
        self._slider_resetting = False
        self._webview_win      = None
        self._slicer_proc      = None
        self._build_thread     = None

        splash.set_status('Building interface…')
        self._build_ui()

        # Restore slicer path from config (overrides hardcoded default)
        if not initial_dir and cfg.get('slicer_exe'):
            self.slicer_var.set(cfg['slicer_exe'])

        self.bind('<Left>',  lambda e: self._nav(-1))
        self.bind('<Right>', lambda e: self._nav(+1))

        self._settings_root_dir = load_config().get('root_dir', '')

        splash.set_status('Ready!')
        self.after(800, lambda: self._finish_startup(splash, initial_dir))

    # ── UI Construction ───────────────────────────────────────────────────────

    def _show_about(self):
        dlg = tk.Toplevel(self)
        dlg.title('About')
        dlg.configure(bg='#0f0f1a')
        dlg.geometry('440x320')
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()

        outer = tk.Frame(dlg, bg='#2a2a4e', padx=2, pady=2)
        outer.pack(fill='both', expand=True)
        inner = tk.Frame(outer, bg='#0f0f1a')
        inner.pack(fill='both', expand=True, padx=16, pady=16)

        tk.Label(inner, text='🦷  Teeth Segmentation Viewer',
                 font=('Segoe UI', 14, 'bold'),
                 bg='#0f0f1a', fg='#e0e0f0').pack(anchor='w')

        tk.Label(inner, text='Version 1.1.2',
                 font=('Segoe UI', 10),
                 bg='#0f0f1a', fg='#4CAF50').pack(anchor='w', pady=(2, 12))

        desc = (
            'This program opens multiple .nii.gz segmentation files at once,\n'
            'reducing the time taken to import them one by one into 3D Slicer.'
        )
        tk.Label(inner, text=desc, font=('Segoe UI', 9),
                 bg='#0f0f1a', fg='#aabbcc',
                 justify='left').pack(anchor='w', pady=(0, 12))

        tk.Label(inner, text='Main Features',
                 font=('Segoe UI', 10, 'bold'),
                 bg='#0f0f1a', fg='#e0e0f0').pack(anchor='w')

        features = [
            '1.  Load multiple .nii.gz files from patient/tooth directory structure',
            '2.  View CT scan with segmentation overlay (Enamel / Dentin / Pulp)',
            '3.  View 3D mesh of segmentation in browser',
            '4.  Delete unwanted tooth folders directly',
            '5.  Export DCM + .nii.gz to 3D Slicer in one click',
        ]
        for f in features:
            tk.Label(inner, text=f, font=('Segoe UI', 8),
                     bg='#0f0f1a', fg='#778899',
                     justify='left').pack(anchor='w')

        ttk.Button(inner, text='Close', command=dlg.destroy).pack(
            anchor='e', pady=(16, 0))

        dlg.wait_window()

    def _finish_startup(self, splash, initial_dir):
        splash.close()
        self.deiconify()
        self.lift()
        self.focus_force()

    def _btn(self, parent, text, cmd, bg, hbg, **kw):
        """Helper — creates a flat button with hover effect."""
        font = kw.pop('font', ('Segoe UI', 10))
        b = tk.Button(parent, text=text, command=cmd,
                      bg=bg, fg=C['text'], relief='flat',
                      font=font, activebackground=hbg,
                      activeforeground='white', cursor='hand2',
                      padx=kw.pop('padx', 14), pady=kw.pop('pady', 6),
                      **kw)
        b.bind('<Enter>', lambda e, b=b, h=hbg: b.config(bg=h))
        b.bind('<Leave>', lambda e, b=b, n=bg:  b.config(bg=n))
        return b

    def _build_ui(self):
        # ── Top bar ───────────────────────────────────────────────────────────
        top = tk.Frame(self, bg=C['panel'], pady=8)
        top.pack(fill='x')

        tk.Label(top, text='Patient folder:',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 10)).pack(side='left', padx=(14, 4))

        self.dir_entry = tk.Entry(top, textvariable=self.patient_dir,
                                  width=55, bg=C['card'], fg=C['text'],
                                  insertbackground=C['text'],
                                  relief='flat', font=('Segoe UI', 10),
                                  highlightthickness=1,
                                  highlightbackground=C['border'])
        self.dir_entry.pack(side='left', padx=4, ipady=5)

        self._btn(top, 'Browse…', self._browse,
                  C['btn_nav'], C['btn_nav_h']).pack(side='left', padx=4)

        self.load_btn = self._btn(top, '⏵  Load', self._load_patient,
                                   C['btn_load'], C['btn_load_h'],
                                   font=('Segoe UI', 10, 'bold'))
        self.load_btn.pack(side='left', padx=4)

        # ── 3D Slicer path ────────────────────────────────────────────────
        tk.Label(top, text='3D Slicer:',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 9)).pack(side='left', padx=(18, 4))
        self.slicer_var = tk.StringVar(value=SLICER_EXE_DEFAULT)
        tk.Entry(top, textvariable=self.slicer_var, width=26,
                 bg=C['card'], fg=C['muted'], relief='flat',
                 font=('Segoe UI', 8),
                 insertbackground=C['text']).pack(side='left', padx=2, ipady=4)
        self._btn(top, '…', self._browse_slicer,
                  C['border'], C['btn_nav_h'],
                  padx=6).pack(side='left', padx=2)

        # ── Mask filename ─────────────────────────────────────────────────────
        tk.Label(top, text='Mask file:',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 9)).pack(side='left', padx=(18, 4))
        tk.Entry(top, textvariable=self.mask_fname_var, width=18,
                 bg=C['card'], fg=C['text'], relief='flat',
                 font=('Segoe UI', 9),
                 highlightthickness=1,
                 highlightbackground=C['border'],
                 insertbackground=C['text']).pack(side='left', padx=2, ipady=4)
        # Save mask filename whenever user edits it
        self.mask_fname_var.trace_add('write', self._on_mask_fname_change)

        # ── Status bar ────────────────────────────────────────────────────────
        status_bar = tk.Frame(self, bg=C['panel'], pady=3)
        status_bar.pack(fill='x')

        self.status_var = tk.StringVar(value='Select a patient folder and click Load.')
        tk.Label(status_bar, textvariable=self.status_var,
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 9)).pack(side='left', padx=14)

        self.progress = ttk.Progressbar(status_bar, length=220,
                                         mode='determinate')
        self.progress.pack(side='right', padx=10)

        # ── Main area (left panel + right canvas) ─────────────────────────────
        main = tk.Frame(self, bg=C['bg'])
        main.pack(fill='both', expand=True, padx=0, pady=0)

        # Left: info panel
        self.left = tk.Frame(main, bg=C['panel'], width=240)
        self.left.pack(side='left', fill='y', padx=0)
        self.left.pack_propagate(False)
        self._build_info_panel()

        # Right: slice canvas + nav
        right = tk.Frame(main, bg=C['bg'])
        right.pack(side='left', fill='both', expand=True)

        self._build_nav_bar(right)
        self._build_slice_canvas(right)

    def _build_info_panel(self):
        p = self.left

        tk.Label(p, text='TOOTH INFO', bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 8, 'bold'),
                 pady=10).pack(fill='x', padx=14)

        # Tooth number + counter
        self.lbl_tooth = tk.Label(p, text='—',
                                   bg=C['panel'], fg=C['text'],
                                   font=('Segoe UI', 28, 'bold'))
        self.lbl_tooth.pack(pady=(0, 2))

        self.lbl_counter = tk.Label(p, text='',
                                     bg=C['panel'], fg=C['muted'],
                                     font=('Segoe UI', 9))
        self.lbl_counter.pack()

        ttk.Separator(p, orient='horizontal').pack(fill='x', padx=14, pady=10)

        # Tissue counts
        tk.Label(p, text='TISSUE VOXELS', bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 8, 'bold')).pack(anchor='w', padx=14)

        self.tissue_frame = tk.Frame(p, bg=C['panel'])
        self.tissue_frame.pack(fill='x', padx=14, pady=6)

        self.tissue_labels = {}
        for lbl, (name, color) in TISSUE_LABELS.items():
            row = tk.Frame(self.tissue_frame, bg=C['panel'])
            row.pack(fill='x', pady=2)
            tk.Label(row, text='●', bg=C['panel'], fg=color,
                     font=('Segoe UI', 12)).pack(side='left')
            tk.Label(row, text=name, bg=C['panel'], fg=C['text'],
                     font=('Segoe UI', 10), width=7,
                     anchor='w').pack(side='left', padx=4)
            val = tk.Label(row, text='—', bg=C['panel'], fg=color,
                           font=('Consolas', 10))
            val.pack(side='right')
            self.tissue_labels[lbl] = val

        ttk.Separator(p, orient='horizontal').pack(fill='x', padx=14, pady=12)

        # Action buttons
        self.btn_3d = self._btn(p, '🦷  View 3D',
                                 self._open_3d,
                                 C['btn_3d'], C['btn_3d_h'],
                                 state='disabled', width=22)
        self.btn_3d.pack(fill='x', padx=10, pady=4)

        self.btn_slicer = self._btn(p, '🔬  Export to 3D Slicer',
                                     self._export_to_slicer,
                                     C['btn_slicer'], C['btn_slicer_h'],
                                     state='disabled', width=22)
        self.btn_slicer.pack(fill='x', padx=10, pady=4)

        ttk.Separator(p, orient='horizontal').pack(fill='x', padx=14, pady=8)

        self.btn_delete = self._btn(p, '🗑  Delete This Tooth',
                                    self._delete_tooth,
                                    '#4a1010', '#8b1a1a',
                                    state='disabled', width=22)
        self.btn_delete.pack(fill='x', padx=10, pady=4)

        # Keyboard hint
        tk.Label(p, text='← →  navigate teeth',
                 bg=C['panel'], fg=C['border'],
                 font=('Segoe UI', 8)).pack(pady=(12, 0))

        self._btn(p, 'ℹ  About',
                  self._show_about,
                  C['border'], C['btn_nav'],
                  pady=3).pack(fill='x', padx=10, pady=(8, 4))

    def _build_nav_bar(self, parent):
        bar = tk.Frame(parent, bg=C['bg'], pady=8)
        bar.pack(fill='x', padx=10)

        self.btn_prev = self._btn(bar, '◀  Prev',
                                   lambda: self._nav(-1),
                                   C['btn_nav'], C['btn_nav_h'],
                                   font=('Segoe UI', 11, 'bold'),
                                   state='disabled', padx=20, pady=8)
        self.btn_prev.pack(side='left', padx=6)

        self.btn_next = self._btn(bar, 'Next  ▶',
                                   lambda: self._nav(+1),
                                   C['btn_nav'], C['btn_nav_h'],
                                   font=('Segoe UI', 11, 'bold'),
                                   state='disabled', padx=20, pady=8)
        self.btn_next.pack(side='left', padx=6)

        # Tooth jump dropdown
        tk.Label(bar, text='Jump to:', bg=C['bg'], fg=C['muted'],
                 font=('Segoe UI', 9)).pack(side='left', padx=(20, 4))

        self.jump_var = tk.StringVar()
        self.jump_combo = ttk.Combobox(bar, textvariable=self.jump_var,
                                        state='readonly', width=12,
                                        font=('Segoe UI', 10))
        self.jump_combo.pack(side='left')
        self.jump_combo.bind('<<ComboboxSelected>>', self._on_jump)

        self.axis_var = tk.StringVar(value='Axial (Z)')  # kept for compat

        # Axis selector buttons
        tk.Label(bar, text='Axis:', bg=C['bg'], fg=C['muted'],
                 font=('Segoe UI', 9)).pack(side='left', padx=(20, 4))

        self.view_axis_var = tk.IntVar(value=2)   # 2=Z, 0=X, 1=Y

        for label, val in [('Axial Z', 2), ('Sag X', 0), ('Cor Y', 1)]:
            rb = tk.Radiobutton(bar, text=label,
                                variable=self.view_axis_var, value=val,
                                bg=C['bg'], fg=C['text'],
                                selectcolor=C['border'],
                                activebackground=C['bg'],
                                font=('Segoe UI', 9),
                                command=self._on_axis_btn)
            rb.pack(side='left', padx=2)

        tk.Label(bar, text='Slice:', bg=C['bg'], fg=C['muted'],
                 font=('Segoe UI', 9)).pack(side='left', padx=(14, 4))

        self.slice_var = tk.IntVar(value=0)
        self.slice_scale = tk.Scale(bar, variable=self.slice_var,
                                     from_=0, to=1, orient='horizontal',
                                     length=220, bg=C['bg'], fg=C['text'],
                                     troughcolor=C['border'],
                                     highlightthickness=0, showvalue=True,
                                     command=self._on_slice_drag)
        self.slice_scale.pack(side='left', padx=4)

    def _build_slice_canvas(self, parent):
        # ── Single row: DCM + mask overlay ───────────────────────────────────
        self._webview_win  = None
        self._dcm_vol      = None   # (volume, affine) for current tooth
        self._mask_on_dcm  = None   # mask resampled into DCM space

        self.fig_slice, ax_single = plt.subplots(
            1, 1, figsize=(6, 6), facecolor='#0c0c16')
        # Keep axes_slice as a list for compat with _draw_slices
        self.axes_slice = [ax_single]
        ax_single.set_facecolor('#0c0c16')
        ax_single.axis('off')

        self.canvas_slice = FigureCanvasTkAgg(self.fig_slice, master=parent)
        self.canvas_slice.get_tk_widget().pack(fill='both', expand=True,
                                               padx=8, pady=8)

        ax_single.text(0.5, 0.5, 'Load a patient folder to begin',
                       ha='center', va='center',
                       color=C['muted'], fontsize=11,
                       transform=ax_single.transAxes)
        self.canvas_slice.draw()

    # ── Navigation ────────────────────────────────────────────────────────────

    def _nav(self, direction):
        if not self.tooth_entries:
            return
        new_idx = self.current_idx + direction
        new_idx = max(0, min(new_idx, len(self.tooth_entries) - 1))
        if new_idx != self.current_idx:
            self.current_idx = new_idx
            self._show_tooth(self.current_idx)

    def _on_jump(self, _event=None):
        val = self.jump_var.get()
        if not val:
            return
        num = int(val.split()[1])
        for i, (n, _) in enumerate(self.tooth_entries):
            if n == num:
                self.current_idx = i
                self._show_tooth(i)
                break

    # ── Load patient ──────────────────────────────────────────────────────────

    def _browse(self):
        # Priority: current patient_dir → its parent → root_dir setting → home
        current = self.patient_dir.get().strip()
        if current and os.path.isdir(current):
            init = current
        elif current and os.path.isdir(os.path.dirname(current)):
            init = os.path.dirname(current)
        else:
            init = (getattr(self, '_settings_root_dir', None)
                    or load_config().get('root_dir', '')
                    or os.path.expanduser('~'))
        d = filedialog.askdirectory(
            title='Select patient folder',
            initialdir=init if os.path.isdir(init) else os.path.expanduser('~'))
        if d:
            self.patient_dir.set(d)
            cfg = load_config()
            cfg['patient_dir'] = d
            save_config(cfg)

    def _on_mask_fname_change(self, *_):
        """Auto-save mask filename to config whenever it changes."""
        cfg = load_config()
        cfg['mask_filename'] = self.mask_fname_var.get().strip() or MASK_FILENAME
        save_config(cfg)

    def _browse_slicer(self):
        p = filedialog.askopenfilename(
            title='Select Slicer.exe',
            filetypes=[('Executable', '*.exe'), ('All files', '*.*')])
        if p:
            self.slicer_var.set(p)

    def _open_settings(self):
        """Modal settings dialog for Slicer path and root data folder."""
        dlg = tk.Toplevel(self)
        dlg.title('Settings')
        dlg.configure(bg=C['panel'])
        dlg.geometry('680x400')
        dlg.resizable(True, False)
        dlg.transient(self)
        dlg.grab_set()

        pad = {'padx': 16, 'pady': 6}

        # ── 3D Slicer exe ─────────────────────────────────────────────────────
        tk.Label(dlg, text='3D Slicer executable (.exe)',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 9, 'bold')).grid(
                     row=0, column=0, columnspan=3, sticky='w', **pad)

        slicer_var = tk.StringVar(value=self.slicer_var.get())
        slicer_entry = tk.Entry(dlg, textvariable=slicer_var,
                                bg=C['card'], fg=C['text'],
                                insertbackground=C['text'], relief='flat',
                                font=('Segoe UI', 10),
                                highlightthickness=1,
                                highlightbackground=C['border'])
        slicer_entry.grid(row=1, column=0, columnspan=2, sticky='ew',
                          padx=16, pady=(0, 6), ipady=5)

        def browse_slicer():
            p = filedialog.askopenfilename(
                parent=dlg, title='Select Slicer.exe',
                initialdir=os.path.dirname(slicer_var.get()),
                filetypes=[('Executable', '*.exe'), ('All files', '*.*')])
            if p:
                slicer_var.set(p)

        self._btn(dlg, 'Browse...', browse_slicer,
                  C['btn_nav'], C['btn_nav_h'],
                  padx=10).grid(row=1, column=2, padx=(4, 16), pady=(0, 6))

        # Status indicator
        slicer_status = tk.Label(dlg, text='', bg=C['panel'],
                                  font=('Segoe UI', 8))
        slicer_status.grid(row=2, column=0, columnspan=3, sticky='w',
                            padx=16, pady=(0, 4))

        def check_slicer(*_):
            p = slicer_var.get().strip()
            if os.path.isfile(p):
                slicer_status.config(text='  Found', fg=C['enamel'])
            elif p:
                slicer_status.config(text='  Not found at this path', fg=C['pulp'])
            else:
                slicer_status.config(text='', fg=C['muted'])
        slicer_var.trace_add('write', check_slicer)
        check_slicer()

        ttk.Separator(dlg, orient='horizontal').grid(
            row=3, column=0, columnspan=3, sticky='ew', padx=16, pady=8)

        # ── Root data folder ──────────────────────────────────────────────────
        tk.Label(dlg, text='Root segmentation folder  (parent of patient folders)',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 9, 'bold')).grid(
                     row=4, column=0, columnspan=3, sticky='w', **pad)

        root_var = tk.StringVar(value=load_config().get('root_dir', ''))
        root_entry = tk.Entry(dlg, textvariable=root_var,
                              bg=C['card'], fg=C['text'],
                              insertbackground=C['text'], relief='flat',
                              font=('Segoe UI', 10),
                              highlightthickness=1,
                              highlightbackground=C['border'])
        root_entry.grid(row=5, column=0, columnspan=2, sticky='ew',
                        padx=16, pady=(0, 6), ipady=5)

        def browse_root():
            d = filedialog.askdirectory(
                parent=dlg, title='Select root segmentation folder',
                initialdir=root_var.get() or os.path.expanduser('~'))
            if d:
                root_var.set(d)

        self._btn(dlg, 'Browse...', browse_root,
                  C['btn_nav'], C['btn_nav_h'],
                  padx=10).grid(row=5, column=2, padx=(4, 16), pady=(0, 6))

        tk.Label(dlg,
                 text='Setting a root folder lets you quickly pick patient sub-folders '
                      'from the Browse dialog.',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 8), wraplength=600,
                 justify='left').grid(row=6, column=0, columnspan=3,
                                      sticky='w', padx=16)

        ttk.Separator(dlg, orient='horizontal').grid(
            row=7, column=0, columnspan=3, sticky='ew', padx=16, pady=10)

        # ── Mask filename ─────────────────────────────────────────────────────
        tk.Label(dlg, text='Mask filename inside each tooth_N folder',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 9, 'bold')).grid(
                     row=8, column=0, columnspan=3, sticky='w', padx=16, pady=(0,4))

        mask_fname_var_dlg = tk.StringVar(
            value=self.mask_fname_var.get() or MASK_FILENAME)
        mask_entry = tk.Entry(dlg, textvariable=mask_fname_var_dlg,
                              bg=C['card'], fg=C['text'],
                              insertbackground=C['text'], relief='flat',
                              font=('Segoe UI', 10), width=30,
                              highlightthickness=1,
                              highlightbackground=C['border'])
        mask_entry.grid(row=9, column=0, sticky='w', padx=16, pady=(0,4), ipady=5)

        tk.Label(dlg,
                 text='e.g.  pred_mask.nii.gz  or  mask.nii.gz',
                 bg=C['panel'], fg=C['muted'],
                 font=('Segoe UI', 8)).grid(
                     row=10, column=0, columnspan=3, sticky='w', padx=16)

        ttk.Separator(dlg, orient='horizontal').grid(
            row=11, column=0, columnspan=3, sticky='ew', padx=16, pady=10)

        # ── Buttons ───────────────────────────────────────────────────────────
        btn_frame = tk.Frame(dlg, bg=C['panel'])
        btn_frame.grid(row=8, column=0, columnspan=3, sticky='e',
                       padx=16, pady=(0, 12))

        def apply_and_close():
            self.slicer_var.set(slicer_var.get().strip())
            mfname = mask_fname_var_dlg.get().strip() or MASK_FILENAME
            self.mask_fname_var.set(mfname)
            cfg = load_config()
            cfg['slicer_exe']     = slicer_var.get().strip()
            cfg['root_dir']       = root_var.get().strip()
            cfg['mask_filename']  = mfname
            self._settings_root_dir = root_var.get().strip()
            save_config(cfg)
            dlg.destroy()

        self._btn(btn_frame, 'Cancel', dlg.destroy,
                  C['border'], C['btn_nav_h'],
                  padx=14).pack(side='left', padx=4)
        self._btn(btn_frame, 'Save', apply_and_close,
                  C['btn_load'], C['btn_load_h'],
                  padx=14, font=('Segoe UI', 10, 'bold')).pack(side='left', padx=4)

        dlg.columnconfigure(0, weight=1)
        dlg.wait_window()

    def _load_patient(self):
        path = self.patient_dir.get().strip()
        if not path or not os.path.isdir(path):
            messagebox.showerror('Error', 'Please select a valid patient folder.')
            return

        self.load_btn.config(state='disabled', text='Loading…')
        self.status_var.set('Scanning tooth folders…')
        self.progress['value'] = 0
        self._3d_cache.clear()
        self._dcm_cache.clear()
        self._mask_cache.clear()
        self._td_cache.clear()

        def run():
            mfname = self.mask_fname_var.get().strip() or MASK_FILENAME
            entries = find_tooth_folders(path, mask_filename=mfname)
            if not entries:
                self.after(0, lambda mf=mfname: messagebox.showerror(
                    'Not found',
                    'No tooth_N/' + mf + ' files found in:\n' + path))
                self.after(0, lambda: self.load_btn.config(
                    state='normal', text='⏵  Load'))
                return
            self.after(0, lambda: self._on_patient_loaded(entries))

        threading.Thread(target=run, daemon=True).start()

    def _on_patient_loaded(self, entries):
        self.tooth_entries = entries
        # Persist the successfully loaded patient dir
        cfg = load_config()
        cfg['patient_dir'] = self.patient_dir.get().strip()
        save_config(cfg)
        self.current_idx   = 0
        # _3d_cache initialised above

        # Populate jump dropdown
        opts = ['Tooth ' + str(n) for n, _ in entries]
        self.jump_combo['values'] = opts
        self.jump_combo.set(opts[0])

        # Enable nav buttons
        self.btn_prev.config(state='normal')
        self.btn_next.config(state='normal')
        self.btn_3d.config(state='normal')
        self.btn_slicer.config(state='normal')
        self.btn_delete.config(state='normal')

        self.load_btn.config(state='normal', text='⏵  Load')
        self.progress['value'] = 100
        self.status_var.set(
            str(len(entries)) + ' teeth found in ' +
            os.path.basename(self.patient_dir.get()))

        self._show_tooth(0)
        self.focus_set()

        # Preload all teeth in background
        threading.Thread(target=self._preload_all, daemon=True).start()

    def _preload_all(self):
        """Background: load all tooth masks + DCM volumes + resample masks."""
        mfname = self.mask_fname_var.get().strip() or MASK_FILENAME
        entries = list(self.tooth_entries)
        total = len(entries)

        for i, (tooth_num, tooth_dir) in enumerate(entries):
            # Stop if patient folder was changed
            if self.tooth_entries != entries:
                return

            # Update progress
            pct = int((i + 1) / total * 100)
            self.after(0, lambda p=pct, n=tooth_num:
                       self.status_var.set(
                           'Preloading tooth %d… (%d%%)' % (n, p)))

            # Load tooth mask if not cached
            if tooth_num not in self._td_cache:
                try:
                    td = load_tooth(tooth_dir, mask_filename=mfname)
                    self._td_cache[tooth_num] = td
                except Exception:
                    continue
            else:
                td = self._td_cache[tooth_num]

            # Load DCM if not cached
            dcm_path = td.get('dcm_path')
            if dcm_path and tooth_num not in self._dcm_cache:
                result = load_dcm_volume(dcm_path)
                if result is not None:
                    self._dcm_cache[tooth_num] = result
                    # Resample mask into DCM space
                    if td.get('has_mask', False) and tooth_num not in self._mask_cache:
                        dcm_vol, dcm_aff = result
                        try:
                            resampled = resample_mask_to_dcm(
                                td['data'], td['affine'], dcm_vol.shape, dcm_aff)
                            self._mask_cache[tooth_num] = resampled
                        except Exception:
                            pass

        self.after(0, lambda: self.status_var.set(
            'All teeth preloaded — ' +
            os.path.basename(self.patient_dir.get())))

    # ── Show one tooth ────────────────────────────────────────────────────────

    def _show_tooth(self, idx):
        tooth_num, tooth_dir = self.tooth_entries[idx]

        self.status_var.set('Loading tooth ' + str(tooth_num) + '…')
        self.update_idletasks()

        # Use cached tooth data if available
        mfname = self.mask_fname_var.get().strip() or MASK_FILENAME
        if tooth_num in self._td_cache:
            td = self._td_cache[tooth_num]
        else:
            try:
                td = load_tooth(tooth_dir, mask_filename=mfname)
                self._td_cache[tooth_num] = td
            except Exception as e:
                messagebox.showerror('Load error', str(e))
                return

        self.current_td = td

        # Jump combo sync
        self.jump_combo.set('Tooth ' + str(tooth_num))

        # Info panel
        self.lbl_tooth.config(text='Tooth ' + str(tooth_num))
        self.lbl_counter.config(
            text=str(idx + 1) + ' / ' + str(len(self.tooth_entries)))
        for lbl, widget in self.tissue_labels.items():
            if td.get('has_mask', True):
                count = int((td['data'] == lbl).sum())
                widget.config(text='{:,}'.format(count) if count else '—')
            else:
                widget.config(text='N/A')

        # Nav button states
        self.btn_prev.config(state='normal' if idx > 0 else 'disabled')
        self.btn_next.config(
            state='normal' if idx < len(self.tooth_entries) - 1 else 'disabled')

        # Slice display
        self._reset_slice_slider(td)
        self._draw_slices(tooth_num, td)

        self.status_var.set(
            'Tooth ' + str(tooth_num) + '  ·  tissues: ' +
            ', '.join(td['tissues']) +
            '  ·  ← → to navigate')

        # Use cached DCM+mask if preloaded, else load on demand
        self._dcm_vol     = None
        self._mask_on_dcm = None
        dcm_path = td.get('dcm_path')
        if dcm_path and os.path.isdir(dcm_path):
            if tooth_num in self._dcm_cache:
                # Already preloaded — use immediately
                self._dcm_vol     = self._dcm_cache[tooth_num]
                self._mask_on_dcm = self._mask_cache.get(tooth_num)
                self._reset_slice_slider(td)
                self._draw_slices(tooth_num, td)
            else:
                # Not yet preloaded — load on demand
                for ax in self.axes_slice:
                    ax.cla()
                    ax.set_facecolor('#0c0c16')
                    ax.axis('off')
                has_mask_flag = td.get('has_mask', True)
                loading_msg = 'Loading CT + aligning mask…' if has_mask_flag else 'Loading CT…'
                self.axes_slice[0].text(0.5, 0.5, loading_msg,
                                        ha='center', va='center',
                                        color='#778899', fontsize=11,
                                        transform=self.axes_slice[0].transAxes)
                self.canvas_slice.draw_idle()
                def _load_dcm_bg(dp=dcm_path, tn=tooth_num):
                    vol = load_dcm_volume(dp)
                    self.after(0, lambda v=vol, t=tn: self._on_dcm_loaded(v, t))
                threading.Thread(target=_load_dcm_bg, daemon=True).start()
        else:
            self._clear_dcm_row()

    def _on_dcm_loaded(self, result, tooth_num):
        if not self.tooth_entries:
            return
        current_num = self.tooth_entries[self.current_idx][0]
        if current_num != tooth_num:
            return
        if result is None:
            self._dcm_vol     = None
            self._mask_on_dcm = None
            self._clear_dcm_row()
            return
        dcm_vol, dcm_affine = result
        td = self.current_td
        # If no mask, show DCM directly without resampling
        if td is not None and not td.get('has_mask', True):
            self._dcm_vol     = result
            self._mask_on_dcm = None
            # Reset slider now that DCM shape is known
            self._reset_slice_slider(td)
            self._draw_slices(tooth_num, td)
            return
        if td is not None:
            def _resample(mv=dcm_vol, da=dcm_affine,
                          md=td['data'], ma=td['affine'],
                          tn=tooth_num, res=result):
                try:

                    resampled = resample_mask_to_dcm(md, ma, mv.shape, da)
                except Exception as e:
                    resampled = None
                self.after(0, lambda r=resampled, t=tn, rv=res:
                           self._on_both_ready(rv, r, t))
            threading.Thread(target=_resample, daemon=True).start()

    def _on_both_ready(self, dcm_result, resampled, tooth_num):
        """Called when CT is loaded and mask resampling is done (or failed)."""
        if not self.tooth_entries:
            return
        if self.tooth_entries[self.current_idx][0] != tooth_num:
            return
        self._dcm_vol     = dcm_result
        self._mask_on_dcm = resampled   # may be None if resampling failed
        if self.current_td:
            self._draw_slices(tooth_num, self.current_td)

    def _clear_dcm_row(self):
        for ax in self.axes_slice:
            ax.cla()
            ax.set_facecolor('#0c0c16')
            ax.axis('off')
        self.axes_slice[0].text(0.5, 0.5, 'No DCM folder found',
                                ha='center', va='center',
                                color='#445566', fontsize=10,
                                transform=self.axes_slice[0].transAxes)
        self.canvas_slice.draw_idle()

    def _reset_slice_slider(self, td):
        axis = getattr(self, 'view_axis_var', None)
        ax   = axis.get() if axis else 2
        # For DCM-only teeth, use DCM volume shape for slider range
        if not td.get('has_mask', True) and self._dcm_vol is not None:
            dcm_vol, _ = self._dcm_vol
            n   = dcm_vol.shape[ax]
            mid = n // 2
        else:
            n   = td['data'].shape[ax]
            mid = best_slice(td['data'], ax)
        self._slider_resetting = True
        self.slice_scale.config(to=max(1, n - 1))
        self.slice_var.set(mid)
        self._slider_resetting = False

    def _on_slice_drag(self, _val=None):
        if self.current_td is None or self._slider_resetting:
            return
        # Skip draw if DCM folder exists but CT isn't loaded yet
        if self.current_td.get('dcm_path') and self._dcm_vol is None:
            return
        tooth_num, _ = self.tooth_entries[self.current_idx]
        self._draw_slices(tooth_num, self.current_td)

    def _refresh_slice(self):
        if self.current_td is None:
            return
        self._reset_slice_slider(self.current_td)
        tooth_num, _ = self.tooth_entries[self.current_idx]
        self._draw_slices(tooth_num, self.current_td)

    def _on_axis_btn(self):
        """Called when axis radio button changes."""
        if self.current_td is None:
            return
        self._reset_slice_slider(self.current_td)
        tooth_num, _ = self.tooth_entries[self.current_idx]
        self._draw_slices(tooth_num, self.current_td)

    def _draw_slices(self, tooth_num, td):
        data = td['data']

        # Only draw the currently selected axis
        axis      = self.view_axis_var.get()
        axis_names = {0: 'Sag X', 1: 'Cor Y', 2: 'Axl Z'}

        # Use DCM shape for slider range when no mask
        if not td.get('has_mask', True) and self._dcm_vol is not None:
            dcm_vol_tmp, _ = self._dcm_vol
            primary_max = max(1, dcm_vol_tmp.shape[axis] - 1)
        else:
            primary_max = max(1, data.shape[axis] - 1)
        frac = self.slice_var.get() / primary_max
        sl   = int(round(frac * primary_max))

        axes_to_show = [axis]
        slices       = [sl]
        titles       = [axis_names[axis] + '=' + str(sl)]

        def get_plane(vol, axis, idx):
            idx = max(0, min(idx, vol.shape[axis] - 1))
            if axis == 2: return vol[:, :, idx]
            if axis == 1: return vol[:, idx, :]
            return vol[idx, :, :]

        dcm_result  = self._dcm_vol
        mask_on_dcm = self._mask_on_dcm

        # Reference size = Z (axial) plane square size — same for all axes
        if dcm_result is not None:
            dcm_vol_ref, _ = dcm_result
            z_plane = dcm_vol_ref[:, :, dcm_vol_ref.shape[2]//2].T
        else:
            z_plane = data[:, :, data.shape[2]//2].T
        ref_size = max(z_plane.shape[0], z_plane.shape[1])

        def pad_to_square(img, fill=0):
            """Pad image onto its own natural square — no clipping, no rescaling."""
            h, w = img.shape[:2]
            size = max(h, w)
            ph = (size - h) // 2
            pw = (size - w) // 2
            if img.ndim == 2:
                out = np.full((size, size), fill, dtype=img.dtype)
            else:
                out = np.zeros((size, size, img.shape[2]), dtype=img.dtype)
            out[ph:ph+h, pw:pw+w] = img
            return out

        # dcm_result and mask_on_dcm assigned above

        for ax_plt, axis, sl, title in zip(
                self.axes_slice, axes_to_show, slices, titles):
            ax_plt.cla()
            ax_plt.set_facecolor('#0c0c16')

            if dcm_result is not None:
                dcm_vol, dcm_aff = dcm_result
                # Map slider fraction directly to DCM slice index
                dcm_sl = int(round(frac * max(1, dcm_vol.shape[axis] - 1)))
                dcm_sl = max(0, min(dcm_sl, dcm_vol.shape[axis] - 1))

                # Get planes — transpose so (rows=Y, cols=X) for imshow
                dcm_plane = get_plane(dcm_vol, axis, dcm_sl).T

                # Pad CT to square
                dcm_sq = pad_to_square(dcm_plane, fill=0)
                # Ensure dtype is uint8 for correct vmin/vmax mapping
                if dcm_sq.dtype != np.uint8:
                    dcm_sq = np.clip(dcm_sq, 0, 255).astype(np.uint8)

                # Show CT as base layer
                ax_plt.imshow(dcm_sq, cmap='gray', origin='lower',
                              vmin=0, vmax=255, interpolation='bilinear')

                # Overlay — only if mask exists and is resampled
                has_mask = td.get('has_mask', True)
                if mask_on_dcm is not None and has_mask:
                    mplane = get_plane(mask_on_dcm, axis, dcm_sl).T
                    ov_raw = np.zeros((*mplane.shape, 4), dtype=np.float32)
                    for lbl, rgba in TISSUE_RGBA.items():
                        m = (mplane == lbl)
                        if m.any():
                            ov_raw[m] = rgba
                    ax_plt.imshow(pad_to_square(ov_raw),
                                  origin='lower', interpolation='nearest')
                else:
                    ax_plt.text(0.5, 0.02, 'Aligning mask…',
                                ha='center', va='bottom',
                                color='#aabbcc', fontsize=9,
                                transform=ax_plt.transAxes)
            else:
                # No DCM loaded yet — show placeholder only, no mask preview
                ax_plt.text(0.5, 0.5, 'Loading CT…',
                            ha='center', va='center',
                            color='#778899', fontsize=11,
                            transform=ax_plt.transAxes)

            ax_plt.set_title(title, color='#aabbcc', fontsize=10, pad=4)
            ax_plt.set_aspect('equal')
            ax_plt.axis('off')

        self.fig_slice.set_facecolor('#0c0c16')
        self.fig_slice.tight_layout(pad=0.5)
        self.canvas_slice.draw_idle()

    # ── 3D view ───────────────────────────────────────────────────────────────

    def _open_3d(self):
        if not self.tooth_entries:
            return
        tooth_num, tooth_dir = self.tooth_entries[self.current_idx]

        # Load from cache instantly
        if tooth_num in self._3d_cache:
            self._render_3d_html(self._3d_cache[tooth_num])
            self.status_var.set('Tooth ' + str(tooth_num) + ' — 3D view (cached)')
            return

        self.btn_3d.config(state='disabled', text='Building 3D…')
        self.status_var.set('Building 3D mesh for tooth %d… (this may take ~10s)' % tooth_num)

        def run():
            try:
                mfname = self.mask_fname_var.get().strip() or MASK_FILENAME
                html_path = build_3d_html(tooth_num, tooth_dir, mask_filename=mfname)
                if html_path is None:
                    self.after(0, lambda: messagebox.showinfo(
                        '3D View', 'No mask file found for this tooth.\n3D view requires a segmentation mask.'))
                    self.after(0, lambda: self.btn_3d.config(state='normal', text='🦷  View 3D'))
                    return
                self._3d_cache[tooth_num] = html_path
                self.after(0, lambda p=html_path, n=tooth_num: self._on_3d_ready(n, p))
            except Exception as e:
                self.after(0, lambda err=e: messagebox.showerror('3D build error', str(err)))
                self.after(0, lambda: self.btn_3d.config(
                    state='normal', text='🦷  View 3D'))

        threading.Thread(target=run, daemon=True).start()

    def _on_3d_ready(self, tooth_num, html_path):
        self.btn_3d.config(state='normal', text='🦷  View 3D')
        self.status_var.set('Tooth ' + str(tooth_num) + ' — 3D ready')
        self._render_3d_html(html_path)

    def _render_3d_html(self, html_path):
        """Open Plotly 3D HTML in the default browser."""
        fwd = html_path.replace('\\', '/')
        url = 'file:///' + fwd if not fwd.startswith('/') else 'file://' + fwd
        webbrowser.open(url)
        tooth_num = self.tooth_entries[self.current_idx][0]
        self.status_var.set('Tooth %d — 3D view opened in browser' % tooth_num)

    # ── Export to 3D Slicer ───────────────────────────────────────────────────

    def _export_to_slicer(self):
        if not self.tooth_entries or self.current_td is None:
            return

        tooth_num, tooth_dir = self.tooth_entries[self.current_idx]
        td = self.current_td

        slicer_exe = self.slicer_var.get().strip()
        if not os.path.isfile(slicer_exe):
            messagebox.showerror(
                'Slicer not found',
                'Cannot find Slicer.exe at:\n' + slicer_exe +
                '\n\nPlease update the Slicer path at the top of the window.')
            return

        missing = []
        if td['pred_path'] is None:
            missing.append(PRED_MASK_FILENAME)
        if td['dcm_path'] is None:
            missing.append('dcm/ folder')

        if missing:
            if not messagebox.askyesno(
                'Missing files',
                'The following files were not found for tooth ' +
                str(tooth_num) + ':\n  ' + '\n  '.join(missing) +
                '\n\nOpen 3D Slicer anyway with available files?'):
                return

        # Write a .py startup script for Slicer.
        # - DICOM is imported via DICOMUtils (correct way, not CLI arg)
        # - pred_mask is explicitly loaded as Segmentation (not Volume)
        # - uses QTimer.singleShot to run after Slicer event loop starts
        pred_repr = repr(td['pred_path']) if td['pred_path'] else 'None'
        dcm_repr  = repr(td['dcm_path'])  if td['dcm_path']  else 'None'

        # Strategy:
        # 1. Import DICOM into the database silently (no auto-load)
        # 2. Load segmentation mask automatically
        # 3. User double-clicks the series in DICOM browser to load the volume
        #    The mask will already be in the scene waiting for them.
        lines = [
            "import slicer, qt",
            "from DICOMLib import DICOMUtils",
            "dcm_path  = " + dcm_repr,
            "pred_path = " + pred_repr,
            "",
            "_seg_loaded = [False]",
            "_poll = [None]",
            "",
            "def _try_load_seg():",
            "    if _seg_loaded[0] or not pred_path:",
            "        if _poll[0]: _poll[0].stop()",
            "        return",
            "    if not slicer.util.getNodesByClass('vtkMRMLScalarVolumeNode'):",
            "        return",
            "    _seg_loaded[0] = True",
            "    if _poll[0]: _poll[0].stop()",
            "    try:",
            "        slicer.util.loadSegmentation(pred_path)",
            "        print('TeethViewer: seg loaded OK')",
            "    except Exception as e:",
            "        print('TeethViewer: seg error:', str(e))",
            "",
            "def _init():",
            "    print('TeethViewer: _init running')",
            "    try:",
            "        slicer.mrmlScene.Clear(False)",
            "        slicer.app.processEvents()",
            "        if dcm_path:",
            "            uids = DICOMUtils.importDicom(dcm_path)",
            "            print('TeethViewer: DICOM uids:', uids)",
            "            slicer.app.processEvents()",
            "            slicer.util.selectModule('DICOM')",
            "        if pred_path:",
            "            t = qt.QTimer()",
            "            t.setInterval(500)",
            "            t.connect('timeout()', _try_load_seg)",
            "            t.start()",
            "            _poll[0] = t",
            "    except Exception as e:",
            "        print('TeethViewer: init error:', str(e))",
            "",
            "# startupCompleted is already fired by the time --python-script runs.",
            "# Use a single-shot timer instead — fires after event loop starts.",
            "qt.QTimer.singleShot(0, _init)",
        ]

        script_content = "\n".join(lines)
        tmp = tempfile.NamedTemporaryFile(
            suffix='.py', prefix='tv_slicer_',
            delete=False, dir=tempfile.gettempdir(),
            mode='w', encoding='utf-8')
        tmp.close()  # content written later

        watch_file = os.path.join(tempfile.gettempdir(), 'tv_slicer_cmd.py')

        # Write the tooth load script to the fixed watch path
        with open(watch_file, 'w', encoding='utf-8') as wf:
            wf.write(script_content)

        # Check if Slicer is already running
        def _slicer_is_running():
            try:
                import psutil
                slicer_name = os.path.basename(slicer_exe).lower()
                for p in psutil.process_iter(['name']):
                    if p.info['name'] and p.info['name'].lower() == slicer_name:
                        return True
            except Exception:
                pass
            return False

        if _slicer_is_running():
            # Slicer is open — QFileSystemWatcher will detect the changed file
            # and execute it automatically. No new window needed.
            self.status_var.set(
                'Tooth ' + str(tooth_num) + ' sent to open Slicer')
            return

        # First launch — startup script sets up watcher then runs first load
        startup_lines = [
            "import slicer, qt, os",
            "WATCH = " + repr(watch_file),
            "",
            "def _exec_watch():",
            "    try:",
            "        from DICOMLib import DICOMUtils",
            "        if not os.path.exists(WATCH): return",
            "        with open(WATCH, 'r') as f: code = f.read()",
            "        exec(compile(code, WATCH, 'exec'),",
            "             {'slicer': slicer, 'qt': qt,",
            "              'DICOMUtils': DICOMUtils, 'os': os})",
            "    except Exception as e:",
            "        print('TeethViewer exec error:', str(e))",
            "",
            "# Set up watcher for subsequent tooth changes",
            "_w = qt.QFileSystemWatcher([WATCH])",
            "_w.connect('fileChanged(QString)', lambda _: _exec_watch())",
            "",
            "# First launch: wait 8s for Slicer to fully boot before loading",
            "qt.QTimer.singleShot(8000, _exec_watch)",
        ]

        with open(tmp.name, 'w', encoding='utf-8') as f:
            f.write('\n'.join(startup_lines))

        cmd = [slicer_exe, '--python-script', tmp.name]
        self.status_var.set('Launching 3D Slicer for tooth ' + str(tooth_num) + '...')
        self.btn_slicer.config(state='disabled', text='Launching...')

        def run():
            try:
                import time as _t
                subprocess.Popen(
                    cmd,
                    close_fds=True,
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.after(2000, lambda: self.btn_slicer.config(
                    state='normal', text='\U0001f52c  Export to 3D Slicer'))
                self.after(0, lambda: self.status_var.set(
                    'Tooth ' + str(tooth_num) + ' sent to 3D Slicer'))
            except Exception as e:
                self.after(0, lambda err=e: messagebox.showerror(
                    'Launch error', str(err)))
                self.after(0, lambda: self.btn_slicer.config(
                    state='normal', text='\U0001f52c  Export to 3D Slicer'))

        threading.Thread(target=run, daemon=True).start()

    def _delete_tooth(self):
        if not self.tooth_entries:
            return
        tooth_num, tooth_dir = self.tooth_entries[self.current_idx]

        if not messagebox.askyesno(
            'Delete tooth folder',
            'Permanently delete the folder for Tooth ' + str(tooth_num) + '?\n\n'
            + tooth_dir + '\n\n'
            'This cannot be undone.',
            icon='warning'):
            return

        import shutil
        try:
            shutil.rmtree(tooth_dir)
        except Exception as e:
            messagebox.showerror('Delete failed', str(e))
            return

        # Remove from list
        self.tooth_entries.pop(self.current_idx)
        # Remove from 3D cache if present
        self._3d_cache.pop(tooth_num, None)

        if not self.tooth_entries:
            # No teeth left
            self.btn_prev.config(state='disabled')
            self.btn_next.config(state='disabled')
            self.btn_3d.config(state='disabled')
            self.btn_slicer.config(state='disabled')
            self.btn_delete.config(state='disabled')
            self.lbl_tooth.config(text='—')
            self.lbl_counter.config(text='')
            self.jump_combo['values'] = []
            self.jump_combo.set('')
            self.status_var.set('All teeth deleted.')
            self.current_td = None
            return

        # Update jump dropdown
        opts = ['Tooth ' + str(n) for n, _ in self.tooth_entries]
        self.jump_combo['values'] = opts

        # Navigate to next tooth (or last if we deleted the last one)
        self.current_idx = min(self.current_idx, len(self.tooth_entries) - 1)
        self.status_var.set('Tooth ' + str(tooth_num) + ' deleted.')
        self._show_tooth(self.current_idx)

    def _on_close(self):
        """Clean shutdown — release matplotlib, close temp files, exit process."""
        try:
            plt.close('all')
        except Exception:
            pass
        try:
            self.canvas_slice.get_tk_widget().destroy()
        except Exception:
            pass
        try:
            # Delete temp HTML files
            for p in self._3d_cache.values():
                try:
                    os.remove(p)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass
        # Force-kill the process so no file handles linger
        os._exit(0)

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    initial_dir = sys.argv[1] if len(sys.argv) > 1 else None
    app = TeethViewerApp(initial_dir=initial_dir)
    app.mainloop()