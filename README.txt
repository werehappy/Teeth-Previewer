================================================================
  Teeth Segmentation Viewer
  Version 1.1.2
================================================================

A desktop tool for reviewing AI-generated teeth segmentation masks
before correcting them in 3D Slicer.

Reduces manual import time by letting you browse all tooth
segmentations from a patient folder in one place, rather than
opening each file individually in 3D Slicer.


----------------------------------------------------------------
  FOLDER STRUCTURE
----------------------------------------------------------------

  patient_folder/
      tooth_1/
          pred_mask.nii.gz    (segmentation mask)
          dcm/                (DICOM folder)
      tooth_2/
      tooth_3/
      ...

Tissue labels inside each .nii.gz mask:
    1 = Enamel  (green)
    2 = Dentin  (yellow)
    3 = Pulp    (red)

Note: The mask file is optional. Folders with only a dcm/
subfolder are also supported (CT-only mode).


----------------------------------------------------------------
  MAIN FEATURES
----------------------------------------------------------------

1.  Load all tooth folders from a patient directory at once
2.  Navigate between teeth using arrow keys or Prev/Next buttons
3.  View CT scan with segmentation overlay
    - Axial / Sagittal / Coronal views
    - Single slider syncs all axes
    - Toggle between axes with radio buttons
4.  View 3D mesh of segmentation in browser
    - Enamel, Dentin, Pulp rendered as separate layers
    - Interactive: rotate, zoom, toggle layers
5.  Export DCM + segmentation to 3D Slicer in one click
    - DICOM imported into database automatically
    - Segmentation mask loads on top after you open the series
    - Reuses the same Slicer window on subsequent exports
6.  Delete unwanted tooth folders directly from the app
    - Two-step confirmation to prevent accidents
7.  Mask file is optional (CT-only folders supported)
8.  Settings persist across sessions


----------------------------------------------------------------
  REQUIREMENTS
----------------------------------------------------------------

  pip install nibabel numpy matplotlib plotly scipy
              scikit-image pydicom psutil


----------------------------------------------------------------
  USAGE
----------------------------------------------------------------

  Run the executable:
      TeethViewer.exe

  Or run from source:
      python teeth_viewer.py
      python teeth_viewer.py "C:/path/to/patient_folder"


----------------------------------------------------------------
  SETTINGS
----------------------------------------------------------------

Click the Settings button in the top bar to configure:

  - 3D Slicer executable path
  - Root segmentation folder (opens here when browsing)
  - Mask filename (default: pred_mask.nii.gz)

You can also edit the mask filename directly in the top bar
without opening Settings. Changes are saved immediately.

Settings are stored in:
    teeth_viewer_config.json  (same folder as the .exe)


----------------------------------------------------------------
  FILES INCLUDED
----------------------------------------------------------------

  TeethViewer.exe             Main application
  teeth_viewer_config.json    Settings (auto-generated on first run)
  README.txt                  This file


----------------------------------------------------------------
  VERSION HISTORY
----------------------------------------------------------------

  v1.0    Initial release
          - Arrow key navigation between teeth
          - Mask-only slice viewer (Axial / Sagittal / Coronal)
          - 3D mesh view in browser
          - One-click export to 3D Slicer
          - Delete tooth folder

  v1.01   Bug fixes & usability improvements
          - Fixed slice aspect ratio for Sagittal and Coronal views
          - Fixed slice slider not working before changing axis
          - Fixed app not terminating properly (file lock on exit)
          - Fixed 3D Slicer export order (DICOM first, then mask)
          - Added Settings dialog (Slicer path, root folder, mask filename)
          - Settings persist across sessions via config JSON
          - Mask filename editable from top bar
          - Browse dialog now opens from current folder

  v1.1    CT + mask overlay viewer
          - Added DCM viewer with segmentation overlay
            (affine-aligned using DICOM and NIfTI headers)
          - Mask file made optional (CT-only folders supported)
          - Single-axis slice view with axis toggle buttons
          - Slider syncs CT and mask overlay simultaneously
          - Splash screen on launch
          - About dialog with feature list
          - Slice aspect ratio fix across all axes
          - Reuses existing 3D Slicer window on re-export
          - Performance optimisations

  v1.1.1  Preloading
          - All teeth preloaded in background on patient folder load
          - Navigation is now instant after preloading completes
          - Progress shown in status bar during preloading
          - Falls back to on-demand loading if navigating ahead
            of the preloader

  v1.1.2  CT brightness fix
          - Fixed CT images appearing too dark
          - Now uses 1st-99th percentile windowing for normalization
            (same approach as 3D Slicer's default auto-window)
          - Soft tissue and teeth are now clearly visible

================================================================
