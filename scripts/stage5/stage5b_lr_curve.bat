@echo off
REM ==== Stage 5b: constant-LR curve per attack (author 2-bit, no training) ====
REM Question: is the best fine-tuning LR different for PGD and for MI-FGSM / CI-FGSM?
REM Existing stage-1 models (constant LR):
REM   14 const 0.0004 : 13141-13143
REM   02 const 0.004  : 13021-13025
REM   12 const 0.01   : 13121-13123
REM (0.001 = 13131-5 and 0.04 = 13011-5 already done in stage 5; PGD for all already done in stage 1)
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage5b_lr_curve.bat
REM Re-running is safe: finished attacks are skipped (no --force).
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
if not exist "checkpoints\apot\resnet56_2bit\model_best.pth.tar" ( echo [error] Run this from the original QAA-main\CIFAR-10 folder. & exit /b 1 )
set "IDS=13141 13142 13143 13021 13022 13023 13024 13025 13121 13122 13123"
for %%i in (%IDS%) do (
  if not exist "checkpoints\apot\resnet56_2bit_stochastic_%%i\model_best.pth.tar" ( echo [error] model %%i not found & exit /b 1 )
)
echo [start] %date% %time%
for %%a in (mi_fgsm ci_fgsm) do (
  echo [run ] %%a ... logs\matrix_s5b_%%a.txt
  python run_matrix.py --attacks %%a --skip_baselines --qaa_ids %IDS% --out results_s5b_%%a.csv --out_whitebox results_s5b_%%a_whitebox.csv > logs\matrix_s5b_%%a.txt 2>&1
  call echo [done] %%a %%time%%
)
echo.
echo all done. Send: results_s5b_mi_fgsm.csv  results_s5b_ci_fgsm.csv  and the two *_whitebox.csv
findstr /L /C:"!!" logs\matrix_s5b_*.txt
