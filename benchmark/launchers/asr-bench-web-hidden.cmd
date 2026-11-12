@echo off
REM sherpa-embed-asr: ベンチマーク（ブラウザ版）をコンソールの画面なしで起動する。
REM ベンチマーク起動.cmd から呼ばれる。このバッチはすぐ終わり、アプリは pythonw.exe で動く。
REM 終了は画面の「終了」（ブラウザを閉じたまま 5 分たっても終わる）。
REM ログ: %LOCALAPPDATA%\sherpa-embed-asr\bench-web.log
setlocal EnableExtensions
call "%~dp0_resolve_root.cmd" || exit /b 1
set "ASR_PYW="
if exist "%ASR_ROOT%python\pythonw.exe" set "ASR_PYW=%ASR_ROOT%python\pythonw.exe"
if not defined ASR_PYW for %%P in (pythonw.exe) do set "ASR_PYW=%%~$PATH:P"
if not defined ASR_PYW (
  REM pythonw が無い環境: コンソール版のブラウザ起動にする
  endlocal
  call "%~dp0asr-bench-web.cmd" %*
  exit /b
)
start "" "%ASR_PYW%" "%ASR_ROOT%benchmark\asr_bench.py" --web --windowless %*
endlocal & exit /b 0
