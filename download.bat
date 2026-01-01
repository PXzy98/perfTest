@echo off
chcp 65001 >nul
echo ========================================
echo Qwen3 模型下载工具
echo ========================================
echo.

echo [INFO] 准备下载 Qwen3-14B 模型...
echo [INFO] 模型大小约 28GB，请确保有足够的磁盘空间
echo [INFO] 下载速度取决于网络状况
echo.

python download_model.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] 下载失败
    echo.
    echo 可能的解决方案:
    echo 1. 检查网络连接
    echo 2. 使用镜像源: python download_model.py --mirror
    echo 3. 登录 HF: huggingface-cli login
    pause
    exit /b 1
)

echo.
echo ========================================
echo [SUCCESS] 下载完成！
echo ========================================
echo.
echo 下一步：运行 run_test.bat 进行性能测试
echo.
pause

