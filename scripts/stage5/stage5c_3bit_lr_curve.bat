@echo off
REM ==== Stage 5c: constant-LR curve per attack at 3 bits (own 3-bit pre-QAA model) ====
REM Same question as stage 5b, one bitwidth up: does the best constant LR move with the attack?
REM (1) train 3-bit QAA models at the missing constant LRs, seeds 1-3 (1 epoch each):
REM       14 const 0.0004 : 13141-13143   02 const 0.004 : 13021-13023   12 const 0.01 : 13121-13123
REM     (01 = 0.04, 00 = cos_iter, 13 = 0.001 exist from stage 3)
REM (2) PGD for the 9 new models; (3) MI-FGSM and CI-FGSM for all 18 3-bit QAA models + 3-bit pre-QAA
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage5c_3bit_lr_curve.bat
REM Re-running is safe: finished trainings/attacks are skipped.
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
if not exist "checkpoints\apot\resnet56_3bit\train_meta.json" ( echo [error] own 3-bit pre-QAA model not found. Run from QAA-main\CIFAR-10. & exit /b 1 )
for %%i in (13011 13012 13013 13001 13002 13003 13131 13132 13133) do (
  if not exist "checkpoints\apot\resnet56_3bit_stochastic_%%i\model_best.pth.tar" ( echo [error] 3-bit model %%i not found & exit /b 1 )
)
echo [start] %date% %time%

REM ---- (1) training ----
call :T 14 "--sched const --lr_scale 0.01"
call :T 02 "--sched const --lr_scale 0.1"
call :T 12 "--sched const --lr_scale 0.25"
findstr /L /C:"[nan" logs\train_3bit_13*.txt 2>nul

set "NEW=13141 13142 13143 13021 13022 13023 13121 13122 13123"
set "ALL=13011 13012 13013 13001 13002 13003 13131 13132 13133 %NEW%"

REM ---- (2) PGD for the new models ----
echo [pgd ] new 3-bit models ... logs\matrix_s5c_3bit_pgd.txt
python run_matrix.py --bit 3 --attacks pgd --skip_baselines --qaa_ids %NEW% --out results_s5c_3bit_pgd.csv --out_whitebox results_s5c_3bit_pgd_whitebox.csv > logs\matrix_s5c_3bit_pgd.txt 2>&1

REM ---- (3) MI-FGSM and CI-FGSM for all 3-bit QAA models + 3-bit pre-QAA ----
for %%a in (mi_fgsm ci_fgsm) do (
  echo [run ] 3-bit %%a ... logs\matrix_s5c_3bit_%%a.txt
  python run_matrix.py --bit 3 --attacks %%a --skip_fp32 --qaa_ids %ALL% --out results_s5c_3bit_%%a.csv --out_whitebox results_s5c_3bit_%%a_whitebox.csv > logs\matrix_s5c_3bit_%%a.txt 2>&1
  call echo [done] %%a %%time%%
)
echo.
echo all done. Send: results_s5c_3bit_pgd.csv  results_s5c_3bit_mi_fgsm.csv  results_s5c_3bit_ci_fgsm.csv  and the three *_whitebox.csv
findstr /L /C:"!!" logs\matrix_s5c_3bit_*.txt
goto :eof

:T
REM %1 = config, %2 = options. seeds 1-3 -> ckpt_id 13<cfg><seed>
for %%s in (1 2 3) do (
  if exist "checkpoints\apot\resnet56_3bit_stochastic_13%~1%%s\model_best.pth.tar" (
    echo [skip ] 3bit 13%~1%%s
  ) else (
    echo [train] 3bit 13%~1%%s  %~2
    python train.py --bit 3 --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 13%~1%%s %~2 > logs\train_3bit_13%~1%%s.txt 2>&1
  )
)
exit /b
