@echo off
REM ==== Stage 4: self-trained 2-bit pre-QAA model ====
REM Question: is the 2-bit result (0.001 constant best under PGD) tied to the author-provided checkpoint?
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage4_own2bit.bat   (stage3.bat must be done: own 3-bit model)
REM
REM Everything runs in a sibling folder  ..\CIFAR-10-own2bit  so that the author's
REM checkpoints\apot\resnet56_2bit and adv_imgs\apot\resnet56_w2a2 in this folder are never touched.
REM Re-running is safe: finished copy/trainings/attacks are skipped.
REM
REM The 2-bit pre-QAA model is trained from the own 3-bit model with weight decay 2e-5.
REM (APoT's public code also initializes its 2-bit model from the 3-bit one with a smaller weight decay; 2e-5 is the value used here.)
REM Training 2-bit directly from the 32-bit model with weight decay 1e-4 (the 3-/4-bit recipe) diverged to NaN
REM in the first epoch; see docs\EXPERIMENTS.md, section 5.
REM This file merges the two files that were actually run (first attempt, then the fixed recipe) into one.
set PYTHONIOENCODING=utf-8
REM ---- make sure the qaa_env environment (with torch) is used ----
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 (
  echo [error] torch not found. Open "Anaconda Prompt", run: conda activate qaa_env
  echo         then run this .bat again from the CIFAR-10 folder.
  exit /b 1
)
if not exist "checkpoints\apot\resnet56_32bit\model_best.pth.tar" (
  echo [error] Run this from the original QAA-main\CIFAR-10 folder.
  exit /b 1
)
if not exist "analyze_stage2.py" (
  echo [error] analyze_stage2.py / run_matrix.py from this repository are not in this folder.
  exit /b 1
)
findstr /L /C:"loss is not finite" train.py > nul
if errorlevel 1 ( echo [error] train.py here is the old one ^(no NaN stop^). Copy code\train.py from this repository. & exit /b 1 )
if not exist "checkpoints\apot\resnet56_3bit\train_meta.json" ( echo [error] own 3-bit pre-QAA model not found. Run stage3.bat first. & exit /b 1 )

set "SRC=%CD%"
for %%I in ("%CD%\..") do set "DST=%%~fI\CIFAR-10-own2bit"

REM ---- (0) separate working folder: code, model definitions, data, targets, 32-bit substitute, own 3-bit model ----
if exist "%DST%\copy_done.txt" (
  echo [skip ] working folder exists: %DST%
) else (
  echo [copy ] %SRC%  -^>  %DST%
  robocopy "%SRC%" "%DST%" /E /XD checkpoints adv_imgs logs __pycache__ /XF *.csv /NFL /NDL /NJH /NJS /NP > nul
  if errorlevel 8 ( echo [error] copy of code/data failed & exit /b 1 )
  robocopy "%SRC%\checkpoints\fp" "%DST%\checkpoints\fp" /E /NFL /NDL /NJH /NJS /NP > nul
  if errorlevel 8 ( echo [error] copy of target models failed & exit /b 1 )
  robocopy "%SRC%\checkpoints\apot\resnet56_32bit" "%DST%\checkpoints\apot\resnet56_32bit" /E /NFL /NDL /NJH /NJS /NP > nul
  if errorlevel 8 ( echo [error] copy of the 32-bit substitute failed & exit /b 1 )
  robocopy "%SRC%\checkpoints\apot\resnet56_3bit" "%DST%\checkpoints\apot\resnet56_3bit" /E /NFL /NDL /NJH /NJS /NP > nul
  if errorlevel 8 ( echo [error] copy of the own 3-bit model failed & exit /b 1 )
  echo copied from %SRC%> "%DST%\copy_done.txt"
)

pushd "%DST%"
if not exist logs mkdir logs
echo [where] working in %CD%

REM ---- (1) pre-QAA 2-bit model: from the own 3-bit model, 30 epochs, cos_iter 0.04 -> 0, wd 2e-5, seed 0 ----
REM train_meta.json is written only after all epochs finish; train.py stops at once if the loss becomes NaN.
if exist "checkpoints\apot\resnet56_2bit\train_meta.json" (
  echo [skip ] own 2-bit pre-QAA model exists
) else (
  echo [qat  ] own 2-bit from own 3-bit, 30 epochs ... see logs\qat_2bit.txt
  python train.py --qat_from checkpoints\apot\resnet56_3bit\model_best.pth.tar --bit 2 --epochs 30 --sched cos_iter --wd 2e-5 --seed 0 --device 0 > logs\qat_2bit.txt 2>&1
)
findstr /L /C:"init:" /C:"[nan" logs\qat_2bit.txt 2>nul
python -c "import json,sys; a=json.load(open(r'checkpoints\apot\resnet56_2bit\train_meta.json'))['final_test_acc']; print('[check] own 2-bit test acc', a); sys.exit(0 if a >= 80 else 1)"
if errorlevel 1 (
  echo [stop ] own 2-bit model is missing or below 80%%. Check logs\qat_2bit.txt
  popd & exit /b 1
)

REM ---- (2) QAA fine-tuning: default (0.04 const), cos_iter, 0.001 const x seeds 1-3 ----
call :T 01 "--sched cosine"
call :T 00 "--sched cos_iter"
call :T 13 "--sched const --lr_scale 0.025"

REM ---- (3) attack + evaluate: own pre-QAA 2-bit and 9 QAA models (PGD, 5 targets) ----
echo [matrix] results_s4_own2bit.csv ...
python run_matrix.py --bit 2 --attacks pgd --skip_fp32 --qaa_ids 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out results_s4_own2bit.csv --out_whitebox results_s4_own2bit_whitebox.csv > logs\matrix_s4_own2bit.txt 2>&1

REM ---- (4) LR=0 control: pre-QAA weights attacked in alternating mode (ID 13151, as in stage 1/3) ----
if not exist "checkpoints\apot\resnet56_2bit_stochastic_13151\model_best.pth.tar" (
  mkdir "checkpoints\apot\resnet56_2bit_stochastic_13151" 2>nul
  copy /Y "checkpoints\apot\resnet56_2bit\model_best.pth.tar" "checkpoints\apot\resnet56_2bit_stochastic_13151\model_best.pth.tar" > nul
  echo [copy ] own 2-bit pre-QAA weights -^> 13151
)
echo [matrix] results_s4_own2bit_lr0.csv ...
python run_matrix.py --bit 2 --attacks pgd --skip_baselines --qaa_ids 13151 --out results_s4_own2bit_lr0.csv --out_whitebox results_s4_own2bit_lr0_whitebox.csv > logs\matrix_s4_own2bit_lr0.txt 2>&1

REM ---- (5) internal metrics (mode accuracies, gradient alignment, weight distance) ----
echo [meas ] stage4_metrics_own2bit.csv ...
python analyze_stage2.py --bit 2 --ids pre 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out stage4_metrics_own2bit.csv > logs\analyze_s4_own2bit.txt 2>&1

echo.
echo all done. Send these files from %CD%:
echo   results_s4_own2bit.csv  results_s4_own2bit_whitebox.csv
echo   results_s4_own2bit_lr0.csv  stage4_metrics_own2bit.csv
echo   logs\qat_2bit.txt  checkpoints\apot\resnet56_2bit\train_meta.json
popd
goto :eof

:T
REM %1 = config, %2 = options. seeds 1-3 -> ckpt_id 13<cfg><seed>
for %%s in (1 2 3) do (
  if exist "checkpoints\apot\resnet56_2bit_stochastic_13%~1%%s\model_best.pth.tar" (
    echo [skip ] own2bit 13%~1%%s
  ) else (
    echo [train] own2bit 13%~1%%s  %~2
    python train.py --bit 2 --stochastic 1 --epochs 1 --device 0 --seed %%s --ckpt_id 13%~1%%s %~2 > logs\train_own2bit_13%~1%%s.txt 2>&1
    findstr /L /C:"[nan" logs\train_own2bit_13%~1%%s.txt
  )
)
exit /b
