import torch
from transformers import AutoTokenizer
import experiment as e
from pathlib import Path

torch.set_num_threads(2)
print(torch.__version__, torch.cuda.get_device_name())
e.torch = torch
e.tokenizer = AutoTokenizer.from_pretrained('model', local_files_only=True)
e.prompt = e.load(Path('model/config_sentence_transformers.json'))['prompts']['query']
model = e.model_for(True).cuda().eval()
model.print_trainable_parameters()
with torch.no_grad():
    q = e.embed(model,['Başkent neresi?'],True)
    d = e.embed(model,['Ankara.'])
    assert q.shape == d.shape == (1,768) and torch.isfinite(q@d.T).all()
    print(q.shape, d.shape, 'peak MiB', torch.cuda.max_memory_allocated()/2**20)
