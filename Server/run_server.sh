#!/bin/bash
# run_server.sh — Start the Teeth Viewer web app
# Access it in your browser at: http://YOUR_SERVER_IP:8080

cd "$(dirname "$0")"

echo 'Starting Teeth Segmentation Viewer...'
echo 'Open in browser: http://$(hostname -I | awk "{print \$1}"):8080'
echo 'Press Ctrl+C to stop'
echo ''

streamlit run teeth_viewer_web.py \
    --server.port 8080 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
