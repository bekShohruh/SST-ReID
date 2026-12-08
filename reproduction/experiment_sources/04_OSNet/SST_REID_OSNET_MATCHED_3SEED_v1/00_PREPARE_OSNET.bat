@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" -c "import torch, torchvision, numpy, PIL; print('CUDA:',torch.cuda.is_available()); print('Torch', torch.__version__)" || goto :bad
"%PYTHON_EXE%" -c "from osnet_official_adapter import upstream, ensure_weights; m=upstream(); [ensure_weights(n) for n in ('osnet_x0_25','osnet_x0_5')]; print('Original upstream OSNet and ImageNet checkpoints cached')" || goto :bad
"%PYTHON_EXE%" -c "import torch;from osnet_official_adapter import OSNetReviewerWrapper; [(lambda m: print('Checked',n,sum(p.numel() for p in m.parameters())))(OSNetReviewerWrapper(n,751)) for n in ('osnet_x0_25','osnet_x0_5')]" || goto :bad
echo PREPARED. Run 01_SMOKE_OSNET.bat
pause
exit /b 0
:bad
echo PREPARE FAILED - check download connection or manual cache instructions.
pause
exit /b 1
