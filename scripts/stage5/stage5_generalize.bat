@echo off
REM ==== Stage 5: does the low constant LR (0.001) still win beyond PGD and the 5 default targets? ====
REM Uses the 15 existing author-2-bit QAA models (no training):
REM   01 released 0.04 const : 13011-13015
REM   00 cos_iter            : 13001-13005
REM   13 0.001 const         : 13131-13135
REM   + 2-bit pre-QAA and the 32-bit substitute as baselines
REM Part A: PGD on 8 hold-out targets (existing PGD images, evaluation only)
REM Part B: MI-FGSM, CI-FGSM, FIA on the 5 default targets (new images; existing ones are skipped)
REM Each part writes its own CSV, so finished parts survive if a later part fails.
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage5_generalize.bat
REM Re-running is safe: finished attacks are skipped (no --force).
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
if not exist "checkpoints\apot\resnet56_2bit\model_best.pth.tar" ( echo [error] Run this from the original QAA-main\CIFAR-10 folder. & exit /b 1 )
findstr /L /C:"googlenet" utils.py > nul
if errorlevel 1 ( echo [error] utils.py lacks the hold-out target branches ^(docs\HOLDOUT_TARGETS.md^). & exit /b 1 )
for %%i in (13011 13012 13013 13014 13015 13001 13002 13003 13004 13005 13131 13132 13133 13134 13135) do (
  if not exist "checkpoints\apot\resnet56_2bit_stochastic_%%i\model_best.pth.tar" ( echo [error] model %%i not found & exit /b 1 )
)
set "IDS=13011 13012 13013 13014 13015 13001 13002 13003 13004 13005 13131 13132 13133 13134 13135"
echo [start] %date% %time%

REM ---- Part A: PGD, 8 hold-out targets ----
echo [A] PGD hold-out targets ... logs\matrix_s5_holdout.txt
python run_matrix.py --attacks pgd --targets resnet34 vgg11_bn vgg13_bn vgg16_bn densenet161 densenet169 googlenet inception_v3 --qaa_ids %IDS% --out results_s5_holdout_pgd.csv --out_whitebox results_s5_holdout_pgd_whitebox.csv > logs\matrix_s5_holdout.txt 2>&1
echo [A] done %time%

REM ---- Part B: other attacks, 5 default targets (FIA last: slowest) ----
for %%a in (mi_fgsm ci_fgsm fia) do (
  echo [B] %%a ... logs\matrix_s5_%%a.txt
  python run_matrix.py --attacks %%a --qaa_ids %IDS% --out results_s5_%%a.csv --out_whitebox results_s5_%%a_whitebox.csv > logs\matrix_s5_%%a.txt 2>&1
  call echo [B] %%a done %%time%%
)

echo.
echo all done %date% %time%. Send these files from this folder:
echo   results_s5_holdout_pgd.csv  results_s5_mi_fgsm.csv  results_s5_ci_fgsm.csv  results_s5_fia.csv
echo   ^(and the matching *_whitebox.csv files^)
findstr /L /C:"!!" logs\matrix_s5_*.txt
