@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "ROOT=%~dp0"
set "OUT=%ROOT%build\win_cuda"
if not exist "%OUT%" mkdir "%OUT%"

echo Building mflashkv_wincuda.dll (sm_89)...
nvcc -O3 -std=c++17 -arch=sm_89 -shared -Xcompiler "/MD /EHsc /O2" ^
    -I"%ROOT%include" -I"%ROOT%src\win_cuda" ^
    "%ROOT%src\win_cuda\host.cu" ^
    -o "%OUT%\mflashkv_wincuda.dll" -Xlinker "/IMPLIB:%OUT%\mflashkv_wincuda.lib"
if errorlevel 1 exit /b 1

echo Building mflashkv_bench.exe (sm_89)...
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/MD /EHsc /O2" ^
    -I"%ROOT%include" -I"%ROOT%src\win_cuda" ^
    "%ROOT%examples\win_cuda\bench.cu" "%ROOT%src\win_cuda\host.cu" ^
    -o "%OUT%\mflashkv_bench.exe"
if errorlevel 1 exit /b 1

echo Build succeeded!
dir "%OUT%"
