@echo off
title LightRAG Ingestion Monitor
cd /d "%~dp0"
.venv\Scripts\python.exe check_progress.py
pause
