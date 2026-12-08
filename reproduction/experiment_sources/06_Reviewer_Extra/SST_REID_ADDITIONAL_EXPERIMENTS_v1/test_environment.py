from pathlib import Path
import torch,torchvision
import reviewer_models,matched_models,market_reviewer_train,ilids_fourframe_train
from experiment_helpers import locate_market_results
print('Python package import: PASSED')
print('Torch:',torch.__version__,'Torchvision:',torchvision.__version__,'CUDA:',torch.cuda.is_available())
if torch.cuda.is_available():print('GPU:',torch.cuda.get_device_name(0))
try:print('Market results:',locate_market_results())
except Exception as e:print('Market results: NOT LOCATED:',e)
print('Expected models:',list(reviewer_models.MODEL_DESCRIPTIONS.keys()))
print('No data changed; no training started.')
