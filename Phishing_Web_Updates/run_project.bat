@echo off
title LightRAG API Server & WebUI
echo ====================================================
echo   Khoi dong LightRAG API Server va Giao dien WebUI...
echo ====================================================

:: Thiet lap encoding UTF-8 de tranh loi hien thi tren Windows Console
set PYTHONIOENCODING=utf-8

:: Chay may chu LightRAG trong cua so rieng
start "LightRAG Server" cmd /k "set PYTHONIOENCODING=utf-8 && .venv\Scripts\lightrag-server.exe"

:: Doi server khoi dong truoc khi mo trinh duyet
echo Dang doi server khoi dong...
timeout /t 15 /nobreak >nul

:: Tu dong mo trinh duyet den giao dien WebUI
echo Dang mo trinh duyet den: http://localhost:9621/webui/
start "" "http://localhost:9621/webui/"

pause
