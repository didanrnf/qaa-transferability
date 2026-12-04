@echo off
REM ==== Stage 1-A: core controls + LR strength ====
REM QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage1_A.bat
REM Re-running is safe: finished trainings/attacks are skipped.
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
REM ---- make sure the qaa_env environment (with torch) is used ----
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 (
  echo [error] torch not found. Open "Anaconda Prompt", run: conda activate qaa_env
  echo         then run this .bat again from the CIFAR-10 folder.
  exit /b 1
)
call :T 00 "--sched cos_iter"
call :T 01 "--sched cosine"
call :T 02 "--sched const --lr_scale 0.1"
call :T 03 "--sched step_iter --drop_at 0.9 --end_ratio 0.1"
call :T 04 "--sched cos_iter --end_ratio 0.5"
call :T 05 "--sched cos_iter --lr_scale 0.5"
call :T 06 "--sched cos_iter --lr_scale 2"

echo.
echo [matrix] attack + evaluate (PGD, 5 targets) ...
python run_matrix.py --attacks pgd --skip_baselines --qaa_ids 13001 13002 13003 13011 13012 13013 13021 13022 13023 13031 13032 13033 13041 13042 13043 13051 13052 13053 13061 13062 13063 --out results_s1A.csv --out_whitebox results_s1A_whitebox.csv > logs\matrix_results_s1A.txt 2>&1
echo done: results_s1A.csv  results_s1A_whitebox.csv  logs\matrix_results_s1A.txt
goto :eof

:T
REM %1 = config number (2 digits), %2 = train options. 3 seeds -> ckpt_id 13<cfg><seed>
for %%s in (1 2 3) do (
  if exist "checkpoints\apot\resnet56_2bit_stochastic_13%~1%%s\model_best.pth.tar" (
    echo [skip ] 13%~1%%s
  ) else (
    echo [train] 13%~1%%s  %~2
    python train.py --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 13%~1%%s %~2 > logs\train_13%~1%%s.txt 2>&1
  )
)
exit /b
