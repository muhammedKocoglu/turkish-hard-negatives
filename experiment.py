import argparse
import fcntl
import hashlib
import json
import os
import random
import signal
import statistics
import time
from pathlib import Path

from prepare import norm

C = json.loads(Path('config.json').read_text())
METHODS = ['inbatch', 'bm25', 'model', 'curriculum']
JOBS = [(m, s) for m in ['base'] + METHODS for s in C['seeds']]
ROOT = Path('runs')
STOP = ROOT / 'pause'
requested = False


def request_pause(*_):
    global requested
    requested = True


def boundary():
    if requested or STOP.exists():
        raise SystemExit('Duraklatıldı. Devam etmek için ./proje devam')


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        if path.suffix == '.json':
            f.write(json.dumps(value, ensure_ascii=False, indent=2).encode())
        else:
            torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(path):
    if path.suffix == '.json':
        return json.loads(path.read_text())
    return torch.load(path, map_location='cpu', weights_only=True)


def directory(m, s):
    return ROOT / f'{m}-{s}'


def status():
    for m, s in JOBS:
        folder = directory(m, s)
        state = folder / 'progress.json'
        print(folder.name, 'tamamlandı' if (folder/'result.json').exists()
              else load(state) if state.exists() else 'bekliyor')
    if STOP.exists():
        print('Duraklatma istendi.')


def model_for(train):
    from transformers import AutoModel
    model = AutoModel.from_pretrained('model', local_files_only=True,
                                       attn_implementation='sdpa', reference_compile=False)
    if train:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=C['rank'], lora_alpha=C['alpha'], target_modules=['attn.Wqkv', 'attn.Wo']))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def embed(model, texts, query=False):
    if query:
        texts = [prompt.format(text=t) for t in texts]
    x = tokenizer(texts, padding=True, truncation=True,
                  max_length=C['max_length'], return_tensors='pt').to('cuda')
    h = model(**x).last_hidden_state
    mask = x.attention_mask.unsqueeze(-1)
    return torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=1)


def vectors(folder, name, model, texts, query=False):
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), 32):
            path = folder/name/f'{start}.pt'
            if not path.exists():
                parts = []
                for i in range(start, min(start+32, len(texts)), 8):
                    boundary()
                    parts.append(embed(model, texts[i:i+8], query).cpu())
                save(path, torch.cat(parts))
                save(folder/'progress.json', {name: min(start+32, len(texts)), 'toplam': len(texts)})
            chunks.append(load(path))
    return torch.cat(chunks)


def mine(folder, model, data):
    from rank_bm25 import BM25Okapi
    train, n = data['train'], data['n']
    docs = data['docs'][:n]
    dv = vectors(folder, 'docs', model, data['docs'])[:n]
    qv = vectors(folder, 'queries', model, [r[0] for r in train], True)
    normalized = [norm(t) for t in docs]
    bm = BM25Okapi([t.split() for t in normalized])
    pool = []
    for start in range(0, len(train), 32):
        path = folder/'negative'/f'{start}.json'
        if not path.exists():
            rows = []
            for i in range(start, min(start+32, len(train))):
                boundary()
                q, pos, answers = train[i]
                scores = (dv @ qv[i]).tolist()
                limit = min(C['similarity_limit'], scores[pos] - C['margin'])
                lex = bm.get_scores(norm(q).split())
                valid = [j for j in range(n) if j != pos and scores[j] < limit
                         and not any(a in normalized[j] for a in answers)]
                # At most 2B-1 distinct documents can be occupied at selection time.
                count = 2*C['batch']
                if len(valid) < count:
                    raise ValueError(f'Yetersiz negatif, eğitim satırı {i}')
                rows.append(dict(model=sorted(valid, key=scores.__getitem__, reverse=True)[:count],
                                 bm25=sorted(valid, key=lex.__getitem__, reverse=True)[:count],
                                 easy=sorted(valid, key=scores.__getitem__)[:count]))
            save(path, rows)
            save(folder/'progress.json', {'negatif': start+len(rows)})
        pool.extend(load(path))
    save(folder/'pool.json', pool)


def order_for(train, seed, epoch):
    rng = random.Random(seed * 1000 + epoch)
    ids = list(range(len(train)))
    rng.shuffle(ids)
    # Distinct positive documents per microbatch.
    b = C['batch']
    for _ in range(100):
        for i in range(len(ids)):
            used = {train[j][1] for j in ids[i-i%b:i]}
            if train[ids[i]][1] in used:
                j = next((k for k in range(i+1,len(ids)) if train[ids[k]][1] not in used), None)
                if j is None:
                    break
                ids[i], ids[j] = ids[j], ids[i]
        else:
            return ids
        rng.shuffle(ids)
    raise ValueError('Benzersiz paragraf grupları oluşturulamadı')


def candidates(method, epoch, idx, train, pool):
    docs = [train[i][1] for i in idx]
    if method != 'inbatch':
        for i in idx:
            kind = method
            if method == 'curriculum':
                hard = ['bm25', 'model'][i % 2]
                kind = 'easy' if epoch == 0 or (epoch == 1 and (i//2)%2 == 0) else hard
            chosen = next((j for j in pool[i][kind] if j not in docs), None)
            if chosen is None:
                raise ValueError(f'Negatif havuzu tükendi: {i}, {kind}')
            docs.append(chosen)
    return docs


def fit(folder, model, method, seed, data, pool, pilot=False):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    rows = data['train']
    b, acc = C['batch'], C['accumulate']
    assert len(rows) % (b*acc) == 0
    per_epoch = len(rows)//(b*acc)
    total = per_epoch*C['epochs']
    checkpoint = folder/'last.pt'
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C['lr'])
    start = 0
    if checkpoint.exists():
        state = load(checkpoint)
        set_peft_model_state_dict(model, state['weights'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'])
        start = state['step']
    if pilot and start:
        print('İlk adım zaten kayıtlı.')
        return
    model.train()
    for epoch in range(start//per_epoch, C['epochs']):
        order = order_for(rows, seed, epoch)
        for step in range(max(start, epoch*per_epoch), (epoch+1)*per_epoch):
            boundary()
            opt.zero_grad(set_to_none=True)
            value = 0.
            if pilot:
                torch.cuda.synchronize()
                started = time.perf_counter()
                timings = []
            for micro in range(acc):
                boundary()
                k = ((step % per_epoch)*acc+micro)*b
                idx = order[k:k+b]
                docs = candidates(method, epoch, idx, rows, pool)
                q = embed(model, [rows[i][0] for i in idx], True)
                d = embed(model, [data['docs'][j] for j in docs])
                logits = q @ d.T / C['temperature']
                loss = torch.nn.functional.cross_entropy(logits, torch.arange(b, device='cuda'))
                if not torch.isfinite(loss):
                    raise ValueError('Geçersiz kayıp')
                (loss/acc).backward()
                value += loss.item()/acc
                if pilot:
                    timings.append(time.perf_counter()-started)
                boundary()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            save(checkpoint, dict(weights=get_peft_model_state_dict(model), opt=opt.state_dict(),
                                  step=step+1, cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()))
            progress = dict(adım=step+1, toplam=total, loss=value, epoch=epoch+1,
                            peak_mib=torch.cuda.max_memory_allocated()/2**20)
            save(folder/'steps'/f'{step+1}.json', progress)
            save(folder/'progress.json', progress)
            if pilot:
                print('Toplam saniye', time.perf_counter()-started, 'birikimli süreler', timings)
                print('İlk adım kaydedildi. PyTorch tepe belleği (MiB)', torch.cuda.max_memory_allocated()/2**20)
                return
            if step % 10 == 0:
                print(folder.name, step+1, '/', total, value, flush=True)


def metrics(ranks):
    return {**{f'Recall@{k}': statistics.mean(int(r<=k) for r in ranks) for k in (1,5,10)},
            'MRR@10': statistics.mean(1/r if r<=10 else 0 for r in ranks)}


def evaluate(folder, model, data):
    docs = vectors(folder, 'docs', model, data['docs'])
    test = data['test']
    q = vectors(folder, 'test', model, [r[0] for r in test], True)
    gold = torch.tensor([r[1] for r in test])
    ranked = (q @ docs.T).argsort(dim=1, descending=True, stable=True)
    ranks = (ranked.eq(gold[:,None]).int().argmax(dim=1)+1).tolist()
    save(folder/'ranks.json', ranks)
    save(folder/'result.json', metrics(ranks))


def report():
    result = {}
    for method in ['base']+METHODS:
        scores = [load(directory(m,s)/'result.json') for m,s in JOBS if m == method]
        result[method] = {}
        for key in scores[0]:
            vals = [x[key] for x in scores]
            result[method][key] = dict(mean=statistics.mean(vals),
                                        std=statistics.stdev(vals) if len(vals)>1 else None)
    save(ROOT/'summary.json', result)
    print(json.dumps(result, indent=2))


def run(pilot):
    global torch, prompt, tokenizer
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit('CUDA erişilemiyor. CPU eğitimi başlatılmadı.')
    torch.set_num_threads(2)
    fingerprint = hashlib.sha256()
    for f in ['experiment.py','prepare.py','config.json','requirements.lock','SHA256SUMS']:
        fingerprint.update(Path(f).read_bytes())
    for line in Path('SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        with open(name,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                raise SystemExit('Dosya değişti: '+name)
    version = ROOT/'version.json'
    if version.exists() and load(version) != fingerprint.hexdigest():
        raise SystemExit('Deney ayarları değişti. Eski runs dizinini arşivleyin.')
    save(version, fingerprint.hexdigest())
    data = load(Path('data/split.json'))
    tokenizer = AutoTokenizer.from_pretrained('model', local_files_only=True)
    prompt = load(Path('model/config_sentence_transformers.json'))['prompts']['query']
    if pilot:
        seed = C['seeds'][0]
        torch.manual_seed(seed)
        fit(directory('inbatch', seed), model_for(True).cuda(), 'inbatch', seed, data, None, pilot=True)
        return
    base = directory('base',C['seeds'][0])
    for method, seed in JOBS:
        boundary()
        folder = directory(method,seed)
        if (folder/'result.json').exists():
            continue
        print('Başlıyor', folder.name, flush=True)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        model = model_for(method!='base').to('cuda')
        if method == 'base':
            if folder == base and not (base/'pool.json').exists():
                mine(base, model, data)
        else:
            fit(folder, model, method, seed, data, load(base/'pool.json'))
        boundary()
        evaluate(folder, model, data)
        del model
        torch.cuda.empty_cache()
    report()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs='?', default='durum', choices=['durum','dur','devam','pilot'])
    cmd = parser.parse_args().command
    if cmd == 'durum':
        return status()
    ROOT.mkdir(exist_ok=True)
    if cmd == 'dur':
        STOP.touch()
        return print('Duraklatma istendi.')
    with (ROOT/'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Deney zaten çalışıyor.')
        STOP.unlink(missing_ok=True)
        signal.signal(signal.SIGINT, request_pause)
        signal.signal(signal.SIGTERM, request_pause)
        run(cmd == 'pilot')


if __name__ == '__main__':
    main()
