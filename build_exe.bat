@echo off
echo.
echo ================================================
echo   Teeth Viewer - EXE Builder
echo ================================================
echo.
call conda activate joontae
if errorlevel 1 (echo [WARNING] Could not activate joontae - using current Python.)

echo [1/4] Installing PyInstaller...
pip install pyinstaller --upgrade --quiet
if errorlevel 1 (echo [ERROR] Failed. & pause & exit /b 1)

echo [2/4] Installing dependencies...
pip install psutil pydicom --upgrade --quiet
if errorlevel 1 (echo [ERROR] Failed. & pause & exit /b 1)

echo [3/4] Cleaning old build...
if exist build\TeethViewer  rmdir /s /q build\TeethViewer
if exist dist\TeethViewer   rmdir /s /q dist\TeethViewer

echo [4/4] Building...
pyinstaller teeth_viewer.spec --noconfirm
if errorlevel 1 (echo. & echo [ERROR] Build failed. & pause & exit /b 1)

echo.
echo ================================================
echo   BUILD COMPLETE: dist\TeethViewer\TeethViewer.exe
echo   To share: zip the dist\TeethViewer\ folder.
echo ================================================
echo.
pause
