@echo off
REM ==== Stage 6 (overnight): test whether "decay is the robust choice" holds more widely ====
REM Part A  4-bit: constant-LR curve + cos_iter, PGD / MI-FGSM / CI-FGSM (own 4-bit pre-QAA model)
REM           train 14 (0.0004), 02 (0.004), 12 (0.01) x seeds 1-3; 01, 00, 13 exist from stage 3
REM Part B  2-bit: other decay schedules on MI-FGSM / CI-FGSM (existing stage-1 models, no training)
REM           08 linear decay 13081-13083, 09 exponential decay 13091-13093
REM Part C  3-bit: seeds 4 and 5 for all six settings (01 00 13 14 02 12), PGD / MI-FGSM / CI-FGSM
REM Parts run in this order and each writes its own CSVs, so finished parts survive a later failure.
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage6_overnight.bat
REM Re-running is safe: finished trainings/attacks are skipped.
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
findstr /L /C:"loss is not finite" train.py > nul
if errorlevel 1 ( echo [error] train.py here is the old one ^(no NaN stop^). & exit /b 1 )
if not exist "checkpoints\apot\resnet56_4bit\train_meta.json" ( echo [error] own 4-bit pre-QAA model not found & exit /b 1 )
if not exist "checkpoints\apot\resnet56_3bit\train_meta.json" ( echo [error] own 3-bit pre-QAA model not found & exit /b 1 )
for %%i in (13011 13012 13013 13001 13002 13003 13131 13132 13133) do (
  if not exist "checkpoints\apot\resnet56_4bit_stochastic_%%i\model_best.pth.tar" ( echo [error] 4-bit model %%i not found & exit /b 1 )
)
for %%i in (13081 13082 13083 13091 13092 13093) do (
  if not exist "checkpoints\apot\resnet56_2bit_stochastic_%%i\model_best.pth.tar" ( echo [error] 2-bit model %%i not found & exit /b 1 )
)
echo [start] %date% %time%

REM ================= Part A: 4-bit =================
call :T 4 "1 2 3" 14 "--sched const --lr_scale 0.01"
call :T 4 "1 2 3" 02 "--sched const --lr_scale 0.1"
call :T 4 "1 2 3" 12 "--sched const --lr_scale 0.25"
set "NEW4=13141 13142 13143 13021 13022 13023 13121 13122 13123"
set "ALL4=13011 13012 13013 13001 13002 13003 13131 13132 13133 %NEW4%"
echo [A pgd] 4-bit new models
python run_matrix.py --bit 4 --attacks pgd --skip_baselines --qaa_ids %NEW4% --out results_s6_4bit_pgd.csv --out_whitebox results_s6_4bit_pgd_whitebox.csv > logs\matrix_s6_4bit_pgd.txt 2>&1
for %%a in (mi_fgsm ci_fgsm) do (
  echo [A %%a] 4-bit all models
  python run_matrix.py --bit 4 --attacks %%a --skip_fp32 --qaa_ids %ALL4% --out results_s6_4bit_%%a.csv --out_whitebox results_s6_4bit_%%a_whitebox.csv > logs\matrix_s6_4bit_%%a.txt 2>&1
)
call echo [A done] %%time%%

REM ================= Part B: 2-bit other decay schedules =================
for %%a in (mi_fgsm ci_fgsm) do (
  echo [B %%a] 2-bit linear / exp decay
  python run_matrix.py --bit 2 --attacks %%a --skip_baselines --qaa_ids 13081 13082 13083 13091 13092 13093 --out results_s6_2bit_decay_%%a.csv --out_whitebox results_s6_2bit_decay_%%a_whitebox.csv > logs\matrix_s6_2bit_decay_%%a.txt 2>&1
)
call echo [B done] %%time%%

REM ================= Part C: 3-bit seeds 4 and 5 =================
call :T 3 "4 5" 01 "--sched cosine"
call :T 3 "4 5" 00 "--sched cos_iter"
call :T 3 "4 5" 13 "--sched const --lr_scale 0.025"
call :T 3 "4 5" 14 "--sched const --lr_scale 0.01"
call :T 3 "4 5" 02 "--sched const --lr_scale 0.1"
call :T 3 "4 5" 12 "--sched const --lr_scale 0.25"
set "S45=13014 13015 13004 13005 13134 13135 13144 13145 13024 13025 13124 13125"
for %%a in (pgd mi_fgsm ci_fgsm) do (
  echo [C %%a] 3-bit seeds 4-5
  python run_matrix.py --bit 3 --attacks %%a --skip_baselines --qaa_ids %S45% --out results_s6_3bit_s45_%%a.csv --out_whitebox results_s6_3bit_s45_%%a_whitebox.csv > logs\matrix_s6_3bit_s45_%%a.txt 2>&1
)
call echo [C done] %%time%%

echo.
echo all done. Send every results_s6_*.csv in this folder ^(12 files incl. whitebox^).
findstr /L /C:"[nan" logs\train_4bit_13*.txt logs\train_3bit_13*.txt 2>nul
findstr /L /C:"!!" logs\matrix_s6_*.txt
goto :eof

:T
REM %1 = bit, %2 = seeds, %3 = config, %4 = options -> ckpt_id 13<cfg><seed>
for %%s in (%~2) do (
  if exist "checkpoints\apot\resnet56_%~1bit_stochastic_13%~3%%s\model_best.pth.tar" (
    echo [skip ] %~1bit 13%~3%%s
  ) else (
    echo [train] %~1bit 13%~3%%s  %~4
    python train.py --bit %~1 --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 13%~3%%s %~4 > logs\train_%~1bit_13%~3%%s.txt 2>&1
  )
)
exit /b
