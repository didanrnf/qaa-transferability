@echo off
REM ==== Stage 8: re-evaluation with the targets' training-time input normalization (no training) ====
REM The original evaluate.py normalizes target inputs with std (0.2023, 0.1994, 0.2010); the target models
REM (PyTorch_CIFAR10) were trained with (0.2471, 0.2435, 0.2616). This stage re-evaluates the saved
REM adversarial images with both normalizations and adds one missing control.
REM (1) control: BN recalibration of the FINAL weights of the retrained released setting (13161-13163, saved as 1316xbn), PGD
REM (2) re-evaluation of every saved adversarial image set on the 5 default targets (both normalizations;
REM     also the ASR restricted to clean-correct images): results_s8_reeval_default.csv
REM (3) gradient alignment recomputed with the corrected target normalization: stage8_metrics_*.csv
REM (4) re-evaluation of every set on the 8 hold-out targets (longest, last): results_s8_reeval_holdout.csv
REM Needs in this folder: reeval_norm.py and the updated analyze_stage2.py, s2_common.py.
REM Run from the QAA-main\CIFAR-10 folder, (qaa_env) activated:  stage8_reeval.bat
REM Re-running is safe: finished image sets and trainings are skipped.
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
if not exist "reeval_norm.py" ( echo [error] reeval_norm.py not found in this folder. & exit /b 1 )
findstr /L /C:"target_std" analyze_stage2.py > nul
if errorlevel 1 ( echo [error] analyze_stage2.py here is the old one. Copy the new analyze_stage2.py and s2_common.py. & exit /b 1 )
findstr /L /C:"TARGET_STD" s2_common.py > nul
if errorlevel 1 ( echo [error] s2_common.py here is the old one. Copy the new s2_common.py. & exit /b 1 )
if not exist "adv_imgs\apot" ( echo [error] adv_imgs not found. Run this from the original QAA-main\CIFAR-10 folder. & exit /b 1 )
set "OWN=..\CIFAR-10-own2bit"
set "ROOTS=main=./adv_imgs"
if exist "%OWN%\adv_imgs" ( set "ROOTS=main=./adv_imgs own2bit=%OWN%\adv_imgs" ) else ( echo [note ] %OWN%\adv_imgs not found: the self-trained 2-bit sets are skipped )
echo [start] %date% %time%

REM ---- (1) control: BN recalibration on the final weights of the retrained released setting ----
echo [1] BN recalibration of 13161-13163, then PGD ... logs\bn_recal_s8.txt, logs\matrix_s8_bn16.txt
python bn_recal.py --ids 13161 13162 13163 > logs\bn_recal_s8.txt 2>&1
type logs\bn_recal_s8.txt | findstr /L /C:"[done" /C:"[skip" /C:"[miss"
python run_matrix.py --attacks pgd --skip_baselines --qaa_ids 13161bn 13162bn 13163bn --out results_s8_bn16.csv --out_whitebox results_s8_bn16_whitebox.csv > logs\matrix_s8_bn16.txt 2>&1
findstr /L /C:"!!" logs\matrix_s8_bn16.txt
call echo [1 done] %%date%% %%time%%

REM ---- (2) every saved adversarial image set, 5 default targets, both normalizations ----
echo [2] re-evaluation, default targets (one line per image set)
python -u reeval_norm.py --roots %ROOTS% --out results_s8_reeval_default.csv --clean_out results_s8_clean_default.csv
call echo [2 done] %%date%% %%time%%

REM ---- (3) gradient alignment with the corrected target normalization ----
echo [3] alignment metrics ... logs\analyze_s8_*.txt
python analyze_stage2.py --target_std fixed --ids pre fp32 13141 13142 13143 13131 13132 13133 13134 13135 13021 13022 13023 13024 13025 13121 13122 13123 13011 13012 13013 13014 13015 13001 13002 13003 13004 13005 13041 13042 13043 13031 13032 13033 13161 13162 13163 13161avg 13162avg 13163avg 13161avgbn 13162avgbn 13163avgbn 13011bn 13012bn 13013bn 13014bn 13015bn 13001bn 13002bn 13003bn 13131bn 13132bn 13133bn prebn 13161bn 13162bn 13163bn --out stage8_metrics_2bit.csv > logs\analyze_s8_2bit.txt 2>&1
python analyze_stage2.py --target_std fixed --bit 3 --ids pre 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out stage8_metrics_3bit.csv > logs\analyze_s8_3bit.txt 2>&1
python analyze_stage2.py --target_std fixed --bit 4 --ids pre 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out stage8_metrics_4bit.csv > logs\analyze_s8_4bit.txt 2>&1
if exist "%OWN%\checkpoints\apot\resnet56_2bit\model_best.pth.tar" (
  copy /Y analyze_stage2.py "%OWN%\" > nul
  copy /Y s2_common.py "%OWN%\" > nul
  pushd "%OWN%"
  python analyze_stage2.py --target_std fixed --bit 2 --ids pre 13011 13012 13013 13001 13002 13003 13131 13132 13133 --out stage8_metrics_own2bit.csv > logs\analyze_s8_own2bit.txt 2>&1
  popd
  copy /Y "%OWN%\stage8_metrics_own2bit.csv" . > nul
)
findstr /L /C:"[miss" /C:"[error" logs\analyze_s8_*.txt
call echo [3 done] %%date%% %%time%%

REM ---- (4) every saved adversarial image set, 8 hold-out targets, both normalizations ----
echo [4] re-evaluation, hold-out targets (one line per image set)
python -u reeval_norm.py --roots %ROOTS% --targets resnet34 vgg11_bn vgg13_bn vgg16_bn densenet161 densenet169 googlenet inception_v3 --out results_s8_reeval_holdout.csv --clean_out results_s8_clean_holdout.csv
call echo [4 done] %%date%% %%time%%

echo.
echo all done %date% %time%. Send these files from this folder:
echo   results_s8_reeval_default.csv  results_s8_clean_default.csv
echo   results_s8_reeval_holdout.csv  results_s8_clean_holdout.csv
echo   results_s8_bn16.csv  results_s8_bn16_whitebox.csv
echo   stage8_metrics_2bit.csv  stage8_metrics_3bit.csv  stage8_metrics_4bit.csv  stage8_metrics_own2bit.csv
