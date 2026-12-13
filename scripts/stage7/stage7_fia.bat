@echo off
REM ==== Stage 7: FIA for every bitwidth and fine-tuning learning rate (no training) ====
REM Fills the FIA gap: until now FIA was run only for 2-bit 01 / 00 / 13 (stage 5).
REM Part A  2-bit (author pre-QAA): constant 0.0004 / 0.004 / 0.01 + linear / exp decay
REM           14: 13141-13143   02: 13021-13025   12: 13121-13123   08: 13081-13083   09: 13091-13093
REM           (01 / 00 / 13 x seeds 1-5, FP32 and 2-bit pre-QAA already have FIA from stage 5)
REM Part B  3-bit: all six settings x seeds 1-5 (30 models) + 3-bit pre-QAA
REM Part C  4-bit: all six settings x seeds 1-3 (18 models) + 4-bit pre-QAA
REM Each part writes its own CSV, so finished parts survive if a later part fails.
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage7_fia.bat
REM Re-running is safe: finished attacks are skipped (no --force).
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
if not exist "checkpoints\apot\resnet56_2bit\model_best.pth.tar" ( echo [error] Run this from the original QAA-main\CIFAR-10 folder. & exit /b 1 )

set "IDS2=13141 13142 13143 13021 13022 13023 13024 13025 13121 13122 13123 13081 13082 13083 13091 13092 13093"
set "IDS3=13011 13012 13013 13014 13015 13001 13002 13003 13004 13005 13131 13132 13133 13134 13135 13141 13142 13143 13144 13145 13021 13022 13023 13024 13025 13121 13122 13123 13124 13125"
set "IDS4=13011 13012 13013 13001 13002 13003 13131 13132 13133 13141 13142 13143 13021 13022 13023 13121 13122 13123"

REM ---- check that every model exists before starting ----
for %%i in (%IDS2%) do if not exist "checkpoints\apot\resnet56_2bit_stochastic_%%i\model_best.pth.tar" ( echo [error] 2-bit model %%i not found & exit /b 1 )
for %%i in (%IDS3%) do if not exist "checkpoints\apot\resnet56_3bit_stochastic_%%i\model_best.pth.tar" ( echo [error] 3-bit model %%i not found & exit /b 1 )
for %%i in (%IDS4%) do if not exist "checkpoints\apot\resnet56_4bit_stochastic_%%i\model_best.pth.tar" ( echo [error] 4-bit model %%i not found & exit /b 1 )
if not exist "checkpoints\apot\resnet56_3bit\model_best.pth.tar" ( echo [error] 3-bit pre-QAA model not found & exit /b 1 )
if not exist "checkpoints\apot\resnet56_4bit\model_best.pth.tar" ( echo [error] 4-bit pre-QAA model not found & exit /b 1 )
echo [check] all 65 QAA models and both pre-QAA models found
echo [start] %date% %time%

REM ================= Part A: 2-bit =================
echo [A] 2-bit FIA, 17 models ... logs\matrix_s7_2bit_fia.txt
python run_matrix.py --bit 2 --attacks fia --skip_baselines --qaa_ids %IDS2% --out results_s7_2bit_fia.csv --out_whitebox results_s7_2bit_fia_whitebox.csv > logs\matrix_s7_2bit_fia.txt 2>&1
call echo [A done] %%date%% %%time%%

REM ================= Part B: 3-bit =================
echo [B] 3-bit FIA, 30 models + pre-QAA ... logs\matrix_s7_3bit_fia.txt
python run_matrix.py --bit 3 --attacks fia --skip_fp32 --qaa_ids %IDS3% --out results_s7_3bit_fia.csv --out_whitebox results_s7_3bit_fia_whitebox.csv > logs\matrix_s7_3bit_fia.txt 2>&1
call echo [B done] %%date%% %%time%%

REM ================= Part C: 4-bit =================
echo [C] 4-bit FIA, 18 models + pre-QAA ... logs\matrix_s7_4bit_fia.txt
python run_matrix.py --bit 4 --attacks fia --skip_fp32 --qaa_ids %IDS4% --out results_s7_4bit_fia.csv --out_whitebox results_s7_4bit_fia_whitebox.csv > logs\matrix_s7_4bit_fia.txt 2>&1
call echo [C done] %%date%% %%time%%

echo.
echo all done %date% %time%. Send these 6 files from this folder:
echo   results_s7_2bit_fia.csv  results_s7_3bit_fia.csv  results_s7_4bit_fia.csv  ^(and the matching *_whitebox.csv^)
echo Any line below starting with !! means an attack or evaluation failed:
findstr /L /C:"!!" logs\matrix_s7_*.txt
