@echo off
title Stock Price Predictor
cd /d "%~dp0app"
echo Starting Stock Price Predictor...
echo (Keep this window open while using the app. Close it to stop the app.)
echo.
py -3.11 -m streamlit run app.py
pause
