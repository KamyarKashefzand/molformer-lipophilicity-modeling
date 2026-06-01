@echo off
echo Lipophilicity Modeling Runner
echo =============================

if not exist "main.py" (
    echo Error: run this script from the project root directory.
    exit /b 1
)

if "%1"=="install" (
    pip install -r requirements.txt
    exit /b %errorlevel%
)

if "%1"=="baseline" goto :run
if "%1"=="pretrain-mlm" goto :run
if "%1"=="finetune-mlm" goto :run
if "%1"=="influence-selection" goto :run
if "%1"=="peft-experiments" goto :run
if "%1"=="all" goto :run

echo Usage: %0 {install^|baseline^|pretrain-mlm^|finetune-mlm^|influence-selection^|peft-experiments^|all}
echo.
echo Examples:
echo   scripts\run.bat baseline
echo   scripts\run.bat influence-selection --top-negative 50
exit /b 1

:run
python main.py %*
exit /b %errorlevel%
