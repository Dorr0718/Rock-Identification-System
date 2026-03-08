@echo off
REM 在项目根目录下启动岩石标本识别 Web 服务
REM 直接双击本文件即可启动，关闭窗口则服务停止

cd /d "%~dp0"
echo Starting Rock Classification Web Server...
echo.
python -u serve_api.py --ckpt "checkpoints\best.pt" --host 127.0.0.1 --port 8000 --device auto

echo.
echo Server stopped. Press any key to close this window.
pause >nul

