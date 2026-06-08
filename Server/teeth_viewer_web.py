"""
Teeth Segmentation Viewer — Web App (Streamlit)
================================================
Run on your Linux server:
    pip install streamlit nibabel numpy matplotlib plotly scipy scikit-image
    streamlit run teeth_viewer_web.py --server.port 8080 --server.address 0.0.0.0

Then open in your browser:
    http://your.server.ip:8080

Folder structure:
    patient_folder/
        tooth_1/
            pred_mask.nii.gz   (1=Enamel, 2=Dentin, 3=Pulp)
            dcm/
        tooth_2/ ...
"""

import os, re, shutil
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from scipy.ndimage import zoom
from skimage.measure import marching_cubes
import plotly.graph_objects as go
import streamlit as st

# ── Constants ─────────────────────────────────────────────────────────────────

TISSUE_LABELS = {
    1: ('Enamel', '#4CAF50'),
    2: ('Dentin', '#FFC107'),
    3: ('Pulp',   '#F44336'),
}
TISSUE_RGBA = {
    1: (*mcolors.hex2color('#4CAF50'), 0.85),
    2: (*mcolors.hex2color('#FFC107'), 0.85),
    3: (*mcolors.hex2color('#F44336'), 0.92),
}
OPACITY    = {'Enamel': 0.40, 'Dentin': 0.72, 'Pulp': 0.95}
DOWNSAMPLE = 96
BG_COLOR   = 'rgb(12, 12, 22)'

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title='Teeth Segmentation Viewer',
    page_icon='🦷',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
    /* Dark theme */
    .stApp { background-color: #0f0f1a; color: #e0e0f0; }
    section[data-testid="stSidebar"] { background-color: #1a1a2e; }
    .stButton > button {
        width: 100%; border-radius: 6px; border: none;
        font-weight: 600; padding: 8px 0;
    }
    .tooth-title { font-size: 2.4rem; font-weight: 800; color: #e0e0f0; }
    .tooth-counter { font-size: 0.9rem; color: #778899; }
    .tissue-row { display: flex; justify-content: space-between;
                  padding: 3px 0; font-family: monospace; }
    .stNumberInput input { background: #16213e; color: #e0e0f0; }
    div[data-testid="stMetric"] { background: #16213e; border-radius: 8px; padding: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def find_tooth_folders(patient_dir, mask_filename):
    entries = []
    try:
        for name in os.listdir(patient_dir):
            m = re.fullmatch(r'tooth_(\d+)', name, re.IGNORECASE)
            if not m:
                continue
            mask = os.path.join(patient_dir, name, mask_filename)
            if os.path.isfile(mask):
                entries.append((int(m.group(1)), os.path.join(patient_dir, name)))
    except Exception:
        pass
    return sorted(entries, key=lambda x: x[0])


@st.cache_data(show_spinner=False)
def load_tooth(tooth_dir, mask_filename):
    mask_path = os.path.join(tooth_dir, mask_filename)
    img    = nib.load(mask_path)
    data   = np.asarray(img.get_fdata(), dtype=np.int32)
    zooms  = img.header.get_zooms()[:3]
    tissues = [name for lbl, (name, _) in TISSUE_LABELS.items()
               if (data == lbl).any()]
    return data, zooms, tissues


def best_slice(data, axis):
    other  = tuple(i for i in range(3) if i != axis)
    counts = (data != 0).sum(axis=other)
    idx    = np.where(counts)[0]
    return int(idx[len(idx) // 2]) if len(idx) else data.shape[axis] // 2


def make_slice_fig(data, frac):
    """Draw axial / sagittal / coronal slices at fraction frac (0-1)."""
    axes_to_show = [2, 0, 1]   # Axial Z, Sagittal X, Coronal Y
    axis_names   = {0: 'Sag X', 1: 'Cor Y', 2: 'Axl Z'}

    slices = [int(round(frac * max(1, data.shape[a] - 1))) for a in axes_to_show]

    def get_plane(axis, idx):
        if axis == 2: return data[:, :, idx]
        if axis == 1: return data[:, idx, :]
        return data[idx, :, :]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='#0c0c16')
    for ax, axis, sl in zip(axes, axes_to_show, slices):
        plane   = get_plane(axis, sl)
        overlay = np.zeros((*plane.T.shape, 4))
        for lbl, rgba in TISSUE_RGBA.items():
            m = (plane.T == lbl)
            if m.any():
                overlay[m] = rgba

        ax.set_facecolor('#0c0c16')
        ax.imshow(np.where(plane.T != 0, 80, 20),
                  cmap='gray', origin='lower', vmin=0, vmax=255,
                  interpolation='nearest')
        ax.imshow(overlay, origin='lower', interpolation='nearest')
        ax.set_title(axis_names[axis] + '=' + str(sl),
                     color='#aabbcc', fontsize=11, pad=4)
        ax.axis('off')

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


@st.cache_data(show_spinner='Building 3D mesh…')
def build_3d_figure(tooth_dir, mask_filename, tooth_num):
    data   = load_tooth(tooth_dir, mask_filename)[0]
    affine = nib.load(os.path.join(tooth_dir, mask_filename)).affine

    factors = [min(1.0, DOWNSAMPLE / s) for s in data.shape]
    vol     = zoom(data, factors, order=0) if any(f < 1 for f in factors) else data
    scale   = np.diag([1/f for f in factors] + [1.0])
    aff     = affine @ scale

    fig = go.Figure()
    for lbl, (tname, tcolor) in TISSUE_LABELS.items():
        mask = (vol == lbl).astype(np.float32)
        if mask.sum() < 8:
            continue
        try:
            verts, faces, _, _ = marching_cubes(
                mask, level=0.5, allow_degenerate=False, step_size=2)
        except Exception:
            continue
        ones  = np.ones((len(verts), 1))
        world = (aff @ np.hstack([verts, ones]).T).T[:, :3]
        fig.add_trace(go.Mesh3d(
            x=world[:, 0], y=world[:, 1], z=world[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=tcolor, opacity=OPACITY[tname], name=tname,
            showlegend=True,
            hovertemplate='<b>Tooth %d · %s</b><extra></extra>' % (tooth_num, tname),
            lighting=dict(ambient=0.45, diffuse=0.85, specular=0.35,
                          roughness=0.45, fresnel=0.1),
            lightposition=dict(x=100, y=200, z=150),
        ))

    fig.update_layout(
        title=dict(text='Tooth %d — 3D View' % tooth_num,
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
        legend=dict(bgcolor='rgba(20,20,40,0.85)',
                    bordercolor='rgba(255,255,255,0.15)', borderwidth=1),
        margin=dict(l=0, r=0, t=40, b=0),
        height=500,
    )
    return fig

# ── Session state init ────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        'patient_dir':   '',
        'mask_filename': 'pred_mask.nii.gz',
        'tooth_entries': [],
        'tooth_idx':     0,
        'show_3d':       False,
        'confirm_delete': False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('## 🦷 Teeth Viewer')
    st.divider()

    # Patient folder
    st.markdown('**Patient folder**')
    patient_dir = st.text_input(
        'Patient folder path', value=st.session_state.patient_dir,
        placeholder='/home/user/segmentation/565989',
        label_visibility='collapsed')

    mask_filename = st.text_input(
        'Mask filename', value=st.session_state.mask_filename,
        help='Filename of the segmentation mask inside each tooth_N folder')

    if st.button('⏵  Load', type='primary', use_container_width=True):
        if os.path.isdir(patient_dir):
            entries = find_tooth_folders(patient_dir, mask_filename)
            if entries:
                st.session_state.patient_dir   = patient_dir
                st.session_state.mask_filename = mask_filename
                st.session_state.tooth_entries = entries
                st.session_state.tooth_idx     = 0
                st.session_state.show_3d       = False
                st.session_state.confirm_delete = False
                st.success(str(len(entries)) + ' teeth loaded')
            else:
                st.error('No tooth_N/' + mask_filename + ' found')
        else:
            st.error('Folder not found')

    st.divider()

    entries = st.session_state.tooth_entries
    if not entries:
        st.info('Load a patient folder to begin.')
        st.stop()

    # Tooth info
    idx = st.session_state.tooth_idx
    tooth_num, tooth_dir = entries[idx]

    st.markdown('<div class="tooth-title">Tooth ' + str(tooth_num) + '</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="tooth-counter">' + str(idx+1) + ' / ' + str(len(entries)) + '</div>',
                unsafe_allow_html=True)

    st.divider()

    # Tissue voxels
    try:
        data, zooms, tissues = load_tooth(tooth_dir, mask_filename)
        st.markdown('**TISSUE VOXELS**')
        for lbl, (name, color) in TISSUE_LABELS.items():
            count = int((data == lbl).sum())
            col1, col2 = st.columns([1, 1])
            col1.markdown(
                f'<span style="color:{color}">●</span> {name}',
                unsafe_allow_html=True)
            col2.markdown(
                f'<span style="color:{color};font-family:monospace">'
                f'{"—" if count == 0 else f"{count:,}"}</span>',
                unsafe_allow_html=True)
    except Exception as e:
        st.error('Load error: ' + str(e))
        st.stop()

    st.divider()

    # Navigation
    c1, c2 = st.columns(2)
    if c1.button('◀  Prev', disabled=(idx == 0), use_container_width=True):
        st.session_state.tooth_idx -= 1
        st.session_state.show_3d   = False
        st.session_state.confirm_delete = False
        st.rerun()
    if c2.button('Next  ▶', disabled=(idx == len(entries)-1), use_container_width=True):
        st.session_state.tooth_idx += 1
        st.session_state.show_3d   = False
        st.session_state.confirm_delete = False
        st.rerun()

    # Jump dropdown
    jump_options = ['Tooth ' + str(n) for n, _ in entries]
    jumped = st.selectbox('Jump to', jump_options, index=idx,
                          label_visibility='collapsed')
    jumped_idx = jump_options.index(jumped)
    if jumped_idx != idx:
        st.session_state.tooth_idx = jumped_idx
        st.session_state.show_3d   = False
        st.session_state.confirm_delete = False
        st.rerun()

    st.divider()

    # 3D button
    if st.button('🦷  View 3D', use_container_width=True):
        st.session_state.show_3d = not st.session_state.show_3d
        st.rerun()

    st.divider()

    # Delete tooth
    if not st.session_state.confirm_delete:
        if st.button('🗑  Delete This Tooth', use_container_width=True,
                     type='secondary'):
            st.session_state.confirm_delete = True
            st.rerun()
    else:
        st.warning('Delete **Tooth ' + str(tooth_num) + '** permanently?')
        dc1, dc2 = st.columns(2)
        if dc1.button('✅ Yes', use_container_width=True, type='primary'):
            try:
                shutil.rmtree(tooth_dir)
                # Invalidate cache for this tooth
                load_tooth.clear()
                build_3d_figure.clear()
                # Remove from list
                new_entries = [e for e in entries if e[0] != tooth_num]
                st.session_state.tooth_entries = new_entries
                st.session_state.tooth_idx = min(idx, len(new_entries) - 1)
                st.session_state.confirm_delete = False
                st.session_state.show_3d = False
                if new_entries:
                    st.rerun()
                else:
                    st.session_state.tooth_entries = []
                    st.rerun()
            except Exception as e:
                st.error('Delete failed: ' + str(e))
        if dc2.button('❌ No', use_container_width=True):
            st.session_state.confirm_delete = False
            st.rerun()

# ── Main area ─────────────────────────────────────────────────────────────────

# Re-fetch after potential delete
entries    = st.session_state.tooth_entries
if not entries:
    st.title('All teeth deleted.')
    st.stop()

idx        = st.session_state.tooth_idx
tooth_num, tooth_dir = entries[idx]
data, zooms, tissues = load_tooth(tooth_dir, mask_filename)

st.markdown('### Tooth ' + str(tooth_num) +
            '  <span style="color:#778899;font-size:1rem">' +
            str(idx+1) + ' / ' + str(len(entries)) +
            '  ·  tissues: ' + ', '.join(tissues) + '</span>',
            unsafe_allow_html=True)

# ── 3D view ───────────────────────────────────────────────────────────────────

if st.session_state.show_3d:
    with st.spinner('Building 3D mesh…'):
        fig3d = build_3d_figure(tooth_dir, mask_filename, tooth_num)
    st.plotly_chart(fig3d, use_container_width=True)
    st.divider()

# ── Slice viewer ──────────────────────────────────────────────────────────────

# Slider — range based on Z axis
z_max = data.shape[2] - 1
z_mid = best_slice(data, 2)

slice_val = st.slider(
    'Slice (all axes sync)',
    min_value=0, max_value=z_max,
    value=z_mid, key='slice_' + str(tooth_num))

frac = slice_val / max(1, z_max)

fig_slice = make_slice_fig(data, frac)
st.pyplot(fig_slice, use_container_width=True)
plt.close(fig_slice)

# ── Footer ────────────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    '<p style="color:#445566;font-size:0.8rem;text-align:center">'
    'Shape: ' + str(data.shape) +
    '  ·  Spacing: ' +
    ' × '.join(str(round(float(z), 3)) for z in zooms) + ' mm'
    '</p>',
    unsafe_allow_html=True)
