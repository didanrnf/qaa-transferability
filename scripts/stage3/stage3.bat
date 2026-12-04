@echo off
REM ==== Stage 3: other bitwidths (3-bit, 4-bit) ====
REM QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage3.bat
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
call :BIT 3
call :BIT 4
echo.
echo all done: results_s3_3bit.csv results_s3_4bit.csv stage3_metrics_3bit.csv stage3_metrics_4bit.csv
goto :eof

:BIT
REM %1 = bitwidth
set B=%~1
echo.
echo ===== %B%-bit =====
REM ---- (1) pre-QAA %B%-bit model: quantization-aware training from the 32-bit model ----
REM train_meta.json is written only after all epochs finish (an interrupted run is retrained)
if exist "checkpoints\apot\resnet56_%B%bit\train_meta.json" (
  echo [skip ] %B%-bit pre-QAA model exists
) else (
  echo [qat  ] %B%-bit from 32-bit, 30 epochs ... see logs\qat_%B%bit.txt
  python train.py --qat_from checkpoints\apot\resnet56_32bit\model_best.pth.tar --bit %B% --epochs 30 --sched cos_iter --seed 0 --device 0 > logs\qat_%B%bit.txt 2>&1
)
if not exist "checkpoints\apot\resnet56_%B%bit\train_meta.json" (
  echo [error] %B%-bit pre-QAA model was not finished. Check logs\qat_%B%bit.txt
  exit /b 1
)
findstr /L /C:"init:" logs\qat_%B%bit.txt 2>nul
REM ---- (2) QAA fine-tuning: default (0.04 const), cos_iter, 0.001 const x seeds 1-3 ----
call :T 01 "--sched cosine" %B%
call :T 00 "--sched cos_iter" %B%
call :T 13 "--sched const --lr_scale 0.025" %B%
REM ---- (3) attack + evaluate: pre-QAA %B%-bit and 9 QAA models (PGD, 5 targets) ----
echo [matrix] results_s3_%B%bit.csv ...
python run_matrix.py --bit %B% --attacks pgd --skip_fp32 --qaa_ids 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out results_s3_%B%bit.csv --out_whitebox results_s3_%B%bit_whitebox.csv > logs\matrix_s3_%B%bit.txt 2>&1
REM ---- (4) internal metrics ----
echo [meas ] stage3_metrics_%B%bit.csv ...
python analyze_stage2.py --bit %B% --ids pre 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out stage3_metrics_%B%bit.csv > logs\analyze_s3_%B%bit.txt 2>&1
exit /b 0

:T
REM %1 = config, %2 = options, %3 = bitwidth. seeds 1-3 -> ckpt_id 13<cfg><seed>
for %%s in (1 2 3) do (
  if exist "checkpoints\apot\resnet56_%~3bit_stochastic_13%~1%%s\model_best.pth.tar" (
    echo [skip ] %~3bit 13%~1%%s
  ) else (
    echo [train] %~3bit 13%~1%%s  %~2
    python train.py --bit %~3 --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 13%~1%%s %~2 > logs\train_%~3bit_13%~1%%s.txt 2>&1
  )
)
exit /b
