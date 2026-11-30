@echo off
REM ============================================================
REM  serve_ollama.bat - 启动 Ollama 并运行 SchoolX-8.2B
REM  用法: 双击运行，或 serve_ollama.bat "你的问题"
REM ============================================================
setlocal

REM 模型缓存目录（改到非系统盘，避免 C 盘写满）
if "%OLLAMA_MODELS%"=="" set "OLLAMA_MODELS=E:\ollama_cache"

set "MODEL=15594690433/schoolx-8.2b"

echo [INFO] OLLAMA_MODELS = %OLLAMA_MODELS%
echo [INFO] MODEL         = %MODEL%

REM 检查 Ollama 是否在运行
curl -s -o nul -m 3 http://127.0.0.1:11434/api/tags
if errorlevel 1 (
    echo [INFO] 启动 Ollama 服务 ...
    start "" /B ollama serve
    timeout /t 5 /nobreak >nul
)

if "%~1"=="" (
    echo [INFO] 进入交互模式，输入 /bye 退出
    ollama run %MODEL%
) else (
    ollama run %MODEL% "%~1"
)

endlocal