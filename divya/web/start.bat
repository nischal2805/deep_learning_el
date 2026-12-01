@echo off
REM Serves the GPU Lab on http://localhost:8000 and opens it (WebGPU needs http://localhost, not file://)
cd /d "%~dp0"
start "" http://localhost:8000/
python -m http.server 8000 || py -m http.server 8000
