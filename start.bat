@echo off
echo ===================================================
echo Starte Video-Skript Agenten...
echo ===================================================

echo.
echo [1/2] Pruefe und installiere Abhaengigkeiten (npm install)...
if not exist "node_modules\vite\bin\vite.js" (
    echo Vite wurde nicht gefunden. Installiere alle Pakete neu...
    call npm install
) else (
    echo Pakete scheinen bereits installiert zu sein. Führe trotzdem npm install aus, um sicherzugehen...
    call npm install
)

echo.
echo [2/2] Starte Entwicklungsserver (npm run dev)...
call npm run dev

if %ERRORLEVEL% neq 0 (
    echo.
    echo Ein Fehler ist aufgetreten! Bitte scrolle nach oben, um die Fehlermeldung von "npm install" oder "npm run dev" zu sehen.
)

pause

