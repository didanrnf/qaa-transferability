@echo off
REM ==== Stage 9: PGD images projected back to the 8/255 bound, then re-evaluated (no training, no attack) ====
REM The original attack.py saves adversarial images with tensor.mul(255).byte(), which drops the fraction.
REM A pixel on the lower bound (x - 8/255) can therefore be stored one step lower, and the saved PGD images
REM differ from the clean images by up to 9/255 (stage 8: linf_255 = 9 for every PGD set, 8 for the other attacks).
REM This stage clips every saved PGD image to [clean - 8, clean + 8] (0-255 units) and evaluates the clipped
REM images with the targets' training-time normalization, on the 5 default and 8 hold-out targets.
REM Output per image set: ASR, ASR on clean-correct images, max difference before/after, images and pixels over the bound.
REM Needs in this folder: the new reeval_norm.py (with --project). Run from QAA-main\CIFAR-10, (qaa_env) activated:
REM   stage9_project.bat
REM Re-running is safe: finished image sets are skipped.
set PYTHONIOENCODING=utf-8
if /I not "%CONDA_DEFAULT_ENV%"=="qaa_env" call conda activate qaa_env
python -c "import torch, sys; print('[env]', sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if errorlevel 1 ( echo [error] torch not found. Activate qaa_env first. & exit /b 1 )
findstr /L /C:"--project" reeval_norm.py > nul
if errorlevel 1 ( echo [error] reeval_norm.py here is the old one. Copy the new reeval_norm.py. & exit /b 1 )
if not exist "adv_imgs\apot" ( echo [error] adv_imgs not found. Run this from the original QAA-main\CIFAR-10 folder. & exit /b 1 )
set "OWN=..\CIFAR-10-own2bit"
set "ROOTS=main=./adv_imgs"
if exist "%OWN%\adv_imgs" ( set "ROOTS=main=./adv_imgs own2bit=%OWN%\adv_imgs" ) else ( echo [note ] %OWN%\adv_imgs not found: the self-trained 2-bit sets are skipped )
echo [start] %date% %time%

python -u reeval_norm.py --roots %ROOTS% --only "/pgd$" --project 8 --norms fixed --targets resnet18 resnet50 vgg19_bn densenet121 mobilenet_v2 resnet34 vgg11_bn vgg13_bn vgg16_bn densenet161 densenet169 googlenet inception_v3 --out results_s9_pgd_projected.csv --clean_out results_s9_clean.csv

echo.
echo all done %date% %time%. Send these files from this folder:
echo   results_s9_pgd_projected.csv  results_s9_clean.csv
