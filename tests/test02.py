from safetensors.torch import save_file
from transformers import AutoModel
import torch, os
model_dir = '/Users/Minjie_1/Documents/AI/code/my_rag_202605/models/BAAI/bge-m3'
state_dict = torch.load(os.path.join(model_dir, 'pytorch_model.bin'), map_location='cpu')
tensors = {k: v for k, v in state_dict.items()}
save_file(tensors, os.path.join(model_dir, 'model.safetensors'))
print('Done')