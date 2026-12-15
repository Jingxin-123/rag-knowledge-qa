@echo off
rem ============================================
rem RAG 知识库问答系统 - 一键启动
rem 使用前：确认 .env 已填好 API Key 与模型名
rem ============================================
cd /d "%~dp0"
echo 正在启动问答服务，启动完成后请用浏览器打开：
echo   http://127.0.0.1:7860
echo 关闭本窗口即停止服务。
echo.
.venv\Scripts\python src\app.py
pause
