@echo off
REM ==== Stage 2: mechanism analysis ====
REM QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage2.bat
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
REM ---- [1/4] cfg 16: default LR (0.04 const) + average of the last 195 updates (seeds 1-3) ----
for %%s in (1 2 3) do (
  if exist "checkpoints\apot\resnet56_2bit_stochastic_1316%%savg\model_best.pth.tar" (
    echo [skip ] 1316%%s
  ) else (
    echo [train] 1316%%s  --sched cosine --avg_last 195
    python train.py --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 1316%%s --sched cosine --avg_last 195 > logs\train_1316%%s.txt 2>&1
  )
)

REM ---- [2/4] BN statistics recalibration (weights unchanged) ----
echo [bn   ] recalibrating BN statistics ...
python bn_recal.py --ids 13011 13012 13013 13014 13015 13001 13002 13003 13131 13132 13133 13161avg 13162avg 13163avg pre > logs\bn_recal.txt 2>&1
type logs\bn_recal.txt | findstr /L /C:"[done" /C:"[skip" /C:"[miss"

REM ---- [3/4] internal metrics (no attack) ----
echo [meas ] stage2_metrics.csv ...
python analyze_stage2.py --ids pre fp32 13141 13142 13143 13131 13132 13133 13134 13135 13021 13022 13023 13024 13025 13121 13122 13123 13011 13012 13013 13014 13015 13001 13002 13003 13004 13005 13041 13042 13043 13031 13032 13033 13161 13162 13163 13161avg 13162avg 13163avg 13161avgbn 13162avgbn 13163avgbn 13011bn 13012bn 13013bn 13014bn 13015bn 13001bn 13002bn 13003bn 13131bn 13132bn 13133bn prebn --out stage2_metrics.csv > logs\analyze_stage2.txt 2>&1
echo        see logs\analyze_stage2.txt

REM ---- [4/4] attack + evaluate the new substitutes (PGD, 5 targets) ----
echo [matrix] results_s2.csv ...
python run_matrix.py --attacks pgd --skip_baselines --qaa_ids 13161 13162 13163 13161avg 13162avg 13163avg 13161avgbn 13162avgbn 13163avgbn 13011bn 13012bn 13013bn 13014bn 13015bn 13001bn 13002bn 13003bn 13131bn 13132bn 13133bn prebn --out results_s2.csv --out_whitebox results_s2_whitebox.csv > logs\matrix_results_s2.txt 2>&1
echo done: stage2_metrics.csv  results_s2.csv  results_s2_whitebox.csv
