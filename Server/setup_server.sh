#!/bin/bash
# setup_server.sh — Run once on your Linux server to set up the web viewer

echo '=== Teeth Viewer Server Setup ==='

# Install Python packages
pip install streamlit nibabel numpy matplotlib plotly scipy scikit-image --upgrade

echo ''
echo '=== Setup complete ==='
echo 'To start the viewer, run:'
echo '  bash run_server.sh'
