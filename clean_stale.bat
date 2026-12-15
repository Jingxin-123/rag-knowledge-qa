@echo off
chcp 65001 >nul
title 清理 pip 残留目录（请以管理员身份运行）
echo ============================================
echo  清理 .venv 中 pip 升级遗留的 ~ 目录
echo  （建议右键本文件 → 以管理员身份运行）
echo ============================================
echo.
cd /d "%~dp0"

for /d %%d in (.venv\Lib\site-packages\~*) do (
    echo 删除: %%d
    rd /s /q "%%d" 2>nul
)

echo.
echo 剩余残留目录：
dir /b /ad .venv\Lib\site-packages\~* 2>nul
if errorlevel 1 echo 已全部清理干净！
echo.
pause
