@echo off
cd /d "%~dp0"
title TechnicalDoc AI Assistant

echo Iniciando TechnicalDoc AI Assistant en http://127.0.0.1:8000 ...
echo Para detener el servidor, cerra esta ventana o presiona Ctrl+C.
echo.

REM Abre el navegador automaticamente luego de 3 segundos
start "" /b cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"

uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

if errorlevel 1 (
    echo.
    echo Ocurrio un error al iniciar el servidor.
    pause
)
