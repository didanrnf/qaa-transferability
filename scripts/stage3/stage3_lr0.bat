@echo off
REM ==== Stage 3 control: LR=0 (pre-QAA weights) attacked in alternating mode, 3-bit and 4-bit ====
REM QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage3_lr0.bat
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
for %%B in (3 4) do (
  if not exist "checkpoints\apot\resnet56_%%Bbit_stochastic_13151\model_best.pth.tar" (
    mkdir "checkpoints\apot\resnet56_%%Bbit_stochastic_13151" 2>nul
    copy /Y "checkpoints\apot\resnet56_%%Bbit\model_best.pth.tar" "checkpoints\apot\resnet56_%%Bbit_stochastic_13151\model_best.pth.tar" > nul
    echo [copy ] %%B-bit pre-QAA weights -^> 13151
  )
  echo [matrix] results_s3_%%Bbit_lr0.csv ...
  python run_matrix.py --bit %%B --attacks pgd --skip_baselines --qaa_ids 13151 --out results_s3_%%Bbit_lr0.csv --out_whitebox results_s3_%%Bbit_lr0_whitebox.csv > logs\matrix_s3_%%Bbit_lr0.txt 2>&1
)
echo done: results_s3_3bit_lr0.csv results_s3_4bit_lr0.csv
