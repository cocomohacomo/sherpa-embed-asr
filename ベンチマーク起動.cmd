@echo off
REM ダブルクリック用: ブラウザ版ベンチマークを、コンソールの画面なしで起動する
REM （終了は画面の「終了」。コンソールで動かすときは asr-bench-web.cmd）
call "%~dp0benchmark\launchers\asr-bench-web-hidden.cmd" %*
