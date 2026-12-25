@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 main.py
) else (
    python main.py
)
if errorlevel 1 (
    echo.
    echo Не удалось запустить Danya GPT Lite.
    echo Установи Python 3 с официального сайта python.org и повтори запуск.
    pause
)
