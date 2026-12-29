"""Check the first saved update and benchmark extra passages without stepping."""
import time
from pathlib import Path
from unittest.mock import patch
import torch
from peft import get_peft_model_state_dict
import experiment as e

# Historical tests must never read or overwrite the active training checkpoint.
e.ROOT = Path('pilot-arsiv/runs')
e.STOP = e.ROOT/'pause'
e.C = e.load(Path('pilot-arsiv/config.json'))


def verify(folder, model, method, seed, data, pool, pilot):
    path = folder/'last.pt'
    assert path.exists() and pilot and method == 'inbatch'
    state = e.load(path)
    assert state['step'] == 1
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=e.C['lr'])
    with patch.object(torch.optim, 'AdamW', return_value=opt):
        fit(folder, model, method, seed, data, pool, pilot=True)
    weights = get_peft_model_state_dict(model)
    assert weights.keys() == state['weights'].keys()
    assert all(torch.equal(w.cpu(),state['weights'][k]) for k,w in weights.items())
    assert any(w.count_nonzero() for k,w in weights.items() if 'lora_B' in k)
    assert torch.equal(torch.get_rng_state(),state['cpu'])
    assert torch.equal(torch.cuda.get_rng_state(),state['gpu'])
    restored = opt.state_dict()
    assert restored['param_groups'] == state['opt']['param_groups']
    assert len(restored['state']) == len(weights)
    for k,v in restored['state'].items():
        assert all(torch.equal(t.cpu(),state['opt']['state'][k][name]) for name,t in v.items())
    print('OK: LoRA, AdamW, CPU/CUDA RNG',len(weights),flush=True)
    model.train()
    rows = data['train']
    order = e.order_for(rows,seed,0)
    assert (e.C['batch'],e.C['accumulate']) == (2,8)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for k in range(0,16,2):
        ids = order[k:k+2]
        docs = [rows[i][1] for i in ids]
        for j in order[16+k:]:
            if rows[j][1] not in docs:
                docs.append(rows[j][1])
            if len(docs) == 4:
                break
        q = e.embed(model,[rows[i][0] for i in ids],True)
        d = e.embed(model,[data['docs'][i] for i in docs])
        loss = torch.nn.functional.cross_entropy(q@d.T/e.C['temperature'],torch.arange(2,device='cuda'))
        (loss/8).backward()
        assert torch.isfinite(loss)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    torch.cuda.synchronize()
    print('Ek paragraflar, saniye',time.perf_counter()-start,'tepe MiB',torch.cuda.max_memory_allocated()/2**20)


if __name__ == '__main__':
    fit = e.fit
    with patch.object(e,'fit',verify):
        from transformers import AutoTokenizer
        e.torch = torch
        e.tokenizer = AutoTokenizer.from_pretrained('model',local_files_only=True)
        e.prompt = e.load(Path('model/config_sentence_transformers.json'))['prompts']['query']
        e.fit(e.directory('inbatch',42),e.model_for(True).cuda(),'inbatch',42,
              e.load(Path('data/split.json')),None,pilot=True)
