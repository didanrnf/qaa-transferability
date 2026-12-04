@echo off
REM ==== Stage 1-B: constant-LR curve + decay shape ====
REM QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage1_B.bat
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
call :T 12 "--sched const --lr_scale 0.25"
call :T 13 "--sched const --lr_scale 0.025"
call :T 14 "--sched const --lr_scale 0.01"
call :T 11 "--sched cos_iter --end_ratio 0.1"
call :T 07 "--sched cos_iter --lr_scale 0.25"
call :T 08 "--sched linear_iter"
call :T 09 "--sched exp_iter --end_ratio 0.01"
call :T 10 "--sched step_iter --drop_at 0.5 --end_ratio 0.1"

echo.
echo [matrix] attack + evaluate (PGD, 5 targets) ...
python run_matrix.py --attacks pgd --skip_baselines --qaa_ids 13121 13122 13123 13131 13132 13133 13141 13142 13143 13111 13112 13113 13071 13072 13073 13081 13082 13083 13091 13092 13093 13101 13102 13103 --out results_s1B.csv --out_whitebox results_s1B_whitebox.csv > logs\matrix_results_s1B.txt 2>&1
echo done: results_s1B.csv  results_s1B_whitebox.csv  logs\matrix_results_s1B.txt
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
