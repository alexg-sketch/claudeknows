@echo off
rem Double-click this file to chat with your OLMoE model on this computer. Needs 16 GB+ of memory; otherwise use notebooks/olmoe_chat.ipynb in Colab.
rem First run: sets things up (about 5 minutes, ~14 GB download), then asks for your Hugging Face token once.
cd /d "%~dp0"
title OLMoE chat - leave this window open while you chat
where py >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo First run: setting up. This takes a few minutes...
  py -3 -m venv .venv
  if errorlevel 1 ( echo Could not set up Python. & pause & exit /b 1 )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 ( echo Installing failed. The lines above say why. & rmdir /s /q .venv & pause & exit /b 1 )
)
".venv\Scripts\python.exe" server.py --model olmoe %*
pause
