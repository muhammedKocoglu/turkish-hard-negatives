"""Measure fixed groups of 16 queries without updating experiment weights."""
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from peft import set_peft_model_state_dict
import experiment as e

# Historical tests must never read or overwrite the active training checkpoint.
e.ROOT = Path('pilot-arsiv/runs')
e.STOP = e.ROOT/'pause'
e.C = e.load(Path('pilot-arsiv/config.json'))


def measure(model, rows, docs, indices, extra, b):
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    for i in range(0,16,b):
        e.boundary()
        ids = indices[i:i+b]
        passages = [rows[j][1] for j in ids] + extra[i:i+b]
        q = e.embed(model, [rows[j][0] for j in ids], True)
        d = e.embed(model, [docs[j] for j in passages])
        loss = torch.nn.functional.cross_entropy(q @ d.T/e.C['temperature'], torch.arange(b,device='cuda'))
        (loss * (b/16)).backward()
        assert torch.isfinite(loss)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    torch.cuda.synchronize()
    end = time.time()
    return dict(batch=b, extra=bool(extra), seconds=end-start, start=start, end=end,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def main():
    e.torch = torch
    torch.set_num_threads(2)
    data = e.load(Path('data/split.json'))
    rows = data['train']
    e.C['batch'] = 16
    order = e.order_for(rows,42,0)
    indices = order[:16]
    pos = {rows[j][1] for j in indices}
    extra = list(dict.fromkeys(rows[j][1] for j in order[16:] if rows[j][1] not in pos))[:16]
    e.tokenizer = AutoTokenizer.from_pretrained('model',local_files_only=True)
    e.prompt = e.load(Path('model/config_sentence_transformers.json'))['prompts']['query']
    model = e.model_for(True).cuda().train()
    state = e.load(e.ROOT/'inbatch-42/last.pt')
    set_peft_model_state_dict(model,state['weights'])
    measure(model,rows,data['docs'],indices,[],2)  # warm-up
    results = []
    for b in [2,4,8,16]:
        for negatives in [[],extra]:
            try:
                result = measure(model,rows,data['docs'],indices,negatives,b)
            except torch.cuda.OutOfMemoryError:
                result = dict(batch=b,extra=bool(negatives),oom=True)
            print(result,flush=True)
            results.append(result)
            e.save(e.ROOT/'batch-repeat.json',results)


if __name__ == '__main__':
    main()
