@echo off
setlocal
if exist "%~dp0work\.venv\Scripts\python.exe" (
  "%~dp0work\.venv\Scripts\python.exe" -B -X utf8 "%~dp0loyatrace.py" %*
) else (
  python -B -X utf8 "%~dp0loyatrace.py" %*
)
exit /b %errorlevel%
