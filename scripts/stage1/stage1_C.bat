@echo off
REM ==== Stage 1-C: LR=0 control + extra seeds (4,5) ====
REM QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage1_C.bat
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
REM ---- cfg 15: learning rate 0 = pre-QAA 2-bit weights, attacked in stochastic (alternating) mode ----
if not exist "checkpoints\apot\resnet56_2bit_stochastic_13151\model_best.pth.tar" (
  mkdir "checkpoints\apot\resnet56_2bit_stochastic_13151" 2>nul
  copy /Y "checkpoints\apot\resnet56_2bit\model_best.pth.tar" "checkpoints\apot\resnet56_2bit_stochastic_13151\model_best.pth.tar" > nul
  echo [copy ] 13151  pre-QAA weights, no training
)
REM ---- extra seeds 4 and 5 for the key settings ----
call :T 00 "--sched cos_iter"
call :T 01 "--sched cosine"
call :T 02 "--sched const --lr_scale 0.1"
call :T 13 "--sched const --lr_scale 0.025"

echo.
echo [matrix] attack + evaluate (PGD, 5 targets) ...
python run_matrix.py --attacks pgd --skip_baselines --qaa_ids 13151 13004 13005 13014 13015 13024 13025 13134 13135 --out results_s1C.csv --out_whitebox results_s1C_whitebox.csv > logs\matrix_results_s1C.txt 2>&1
echo done: results_s1C.csv  results_s1C_whitebox.csv  logs\matrix_results_s1C.txt
goto :eof

:T
REM %1 = config number (2 digits), %2 = train options. seeds 4,5 -> ckpt_id 13<cfg><seed>
for %%s in (4 5) do (
  if exist "checkpoints\apot\resnet56_2bit_stochastic_13%~1%%s\model_best.pth.tar" (
    echo [skip ] 13%~1%%s
  ) else (
    echo [train] 13%~1%%s  %~2
    python train.py --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 13%~1%%s %~2 > logs\train_13%~1%%s.txt 2>&1
  )
)
exit /b
