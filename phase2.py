"""Second experiment group. Use from the project root."""
import argparse
import fcntl
import hashlib
import math
import random
import signal
import statistics
from pathlib import Path
import experiment as e
from experiment import load,save
from prepare import norm
import runner

R = Path('ikinci')
P = load(R/'plan.json')
SEEDS = P['seeds']
G = P['grid']
e.ROOT = R
e.STOP = R/'pause'


def directory(name,seed):
    # D4 is exactly the first epoch of D1.
    return R/f'{"D1" if name=="D4" else name}-{seed}'


def valdir(name,seed):
    return directory(name,seed)/f'epoch-{G[name][3]}'


def show():
    if (R/'status.json').exists():
        print(load(R/'status.json'))
    for file in sorted(R.glob('*/progress.json')):
        print(file.parent.name,load(file))
    for file in ('choice.json','summary.json'):
        if (R/file).exists(): print(file,load(R/file))
    if e.STOP.exists(): print('Duraklatma istendi.')


def status(message):
    print(message)
    save(R/'status.json',message)


def check():
    digest=hashlib.sha256()
    for f in ['phase2.py','experiment.py','config.json','prepare.py','split2.py','SHA256SUMS',
              'ikinci/plan.json','ikinci/split.json','requirements.lock','runs/base-42/pool.json']:
        digest.update(Path(f).read_bytes())
    for line in Path('SHA256SUMS').read_text().splitlines():
        expected,path=line.split('  ',1)
        with open(path,'rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
                raise ValueError(path)
    version=R/'version.json'
    if version.exists() and load(version)!=digest.hexdigest():
        raise ValueError('Deney sürümü farklı.')
    save(version,digest.hexdigest())


def evaluate(model,folder,part):
    if (folder/'result.json').exists(): return
    rows=D[part]
    # Fixed training distractors and only the relevant held-out paragraphs.
    n,nv=D['n'],D['nv']
    docs=D['docs'][:nv] if part=='val' else D['docs'][:n]+D['docs'][nv:]
    dv=e.vectors(folder,'docs',model,docs)
    qv=e.vectors(folder,'questions',model,[r[0] for r in rows],True)
    assert torch.isfinite(dv).all() and torch.isfinite(qv).all()
    gold=torch.tensor([r[1] for r in rows])-(0 if part=='val' else nv-n)
    order=(qv@dv.T).argsort(dim=1,descending=True,stable=True)
    ranks=(order.eq(gold[:,None]).int().argmax(1)+1).tolist()
    save(folder/'ranks.json',ranks)
    save(folder/'result.json',e.metrics(ranks))
    print(folder,e.metrics(ranks))


def prepare_pool(n):
    target=R/f'pool-{n}.json'
    if target.exists(): return load(target)
    folder=R/f'mine-{n}'
    if n==2000:
        raw=Path('runs/base-42')
        nd=D['n0']
    else:
        raw=folder
        nd=D['n']
        if not (raw/'pool.json').exists():
            status('5000 soru için aday seçimi')
            m=e.model_for(False).cuda()
            e.mine(raw,m,dict(train=D['train'],docs=D['docs'][:nd],n=nd))
            del m
            torch.cuda.empty_cache()
    pool=load(raw/'pool.json')
    def collect(name):
        return torch.cat([load(p) for p in sorted((raw/name).glob('*.pt'),key=lambda p:int(p.stem))])
    dv=collect('docs')[:nd]
    qv=collect('queries')
    normalized=[norm(p) for p in D['docs'][:nd]]
    for i,(q,pos,answers) in enumerate(D['train'][:n]):
        if i%32==0: e.boundary()
        scores=(dv@qv[i]).tolist()
        limit=min(e.C['similarity_limit'],scores[pos]-e.C['margin'])
        valid=[j for j,t in enumerate(normalized) if j!=pos and scores[j]<limit and
               not any(a in t for a in answers)]
        assert set(pool[i]['bm25'])<=set(valid)
        pool[i]['random']=random.Random(20261220+i).sample(valid,32)
    save(target,pool)
    return pool


def candidates(method,ids,rows,pool):
    docs=[rows[i][1] for i in ids]
    selected=ids[:len(ids)//2] if method=='half' else ids
    if method!='inbatch':
        key='random' if method=='random' else 'bm25'
        for i in selected:
            docs.append(next(j for j in pool[i][key] if j not in docs))
    assert len(docs)==len(set(docs))
    return docs


def mask_for(ids,docs,rows,normalized):
    # Only mask an answer outside its own positive. Match whole normalized phrases.
    return [[col!=k and any(' '+a+' ' in normalized[j] for a in rows[i][2])
             for col,j in enumerate(docs)] for k,i in enumerate(ids)]


def train(name,seed,settings,method='bm25'):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    n,lr,rank,epochs=settings
    folder=directory(name,seed)
    if (folder/f'epoch-{epochs}'/'result.json').exists(): return
    status(f'{name} / {seed} / {method}')
    e.C.update(rank=rank,lr=lr)
    pool=prepare_pool(n)
    rows=D['train'][:n]
    b=e.C['batch']
    steps=math.ceil(n/b)
    normalized=[' '+norm(t)+' ' for t in D['docs'][:D['n']]]
    torch.manual_seed(seed)
    m=e.model_for(True).cuda()
    opt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=lr)
    last=folder/'last.pt'
    start=0
    if last.exists():
        state=load(last)
        set_peft_model_state_dict(m,state['weights'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'])
        start=state['step']
        save(folder/'steps'/f'{start}.json',state['log'])
    for epoch in range(epochs):
        ep=folder/f'epoch-{epoch+1}'
        if (ep/'result.json').exists(): continue
        if start>(epoch+1)*steps: raise ValueError('Eksik dönem kaydı')
        m.train()
        order=e.order_for(rows,seed,epoch)
        for k in range(max(0,start-epoch*steps),steps):
            e.boundary()
            ids=order[k*b:(k+1)*b]
            docs=candidates(method,ids,rows,pool)
            opt.zero_grad(set_to_none=True)
            q=e.embed(m,[rows[i][0] for i in ids],True)
            d=e.embed(m,[D['docs'][j] for j in docs])
            logits=q@d.T/e.C['temperature']
            mask=torch.tensor(mask_for(ids,docs,rows,normalized),device='cuda')
            if method=='mask':
                logits=logits.masked_fill(mask,float('-inf'))
            loss=torch.nn.functional.cross_entropy(logits,torch.arange(len(ids),device='cuda'))
            if not torch.isfinite(loss): raise ValueError('Kayıp sonlu değil.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step=epoch*steps+k+1
            log=dict(step=step,total=steps*epochs,epoch=epoch+1,loss=loss.item(),
                     flagged=mask.sum().item(),pairs=len(ids)*(len(docs)-1),size=len(ids))
            save(last,dict(step=step,log=log,weights=get_peft_model_state_dict(m),
                           opt=opt.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
            save(folder/'steps'/f'{step}.json',log)
            save(folder/'progress.json',log)
            if step%25==0: print(name,seed,log)
        e.boundary()
        save(ep/'adapter.pt',get_peft_model_state_dict(m))
        status(f'{name} / {seed} / doğrulama {epoch+1}')
        evaluate(m,ep,'val')
        status(f'{name} / {seed} / {epoch+1} tur tamamlandı')
    del m,opt
    torch.cuda.empty_cache()


def choose():
    scores={name:load(valdir(name,42)/'result.json') for name in G}
    winner=max(P['eligible'],key=lambda x:(scores[x][P['primary']],scores[x]['Recall@1']))
    decision=dict(winner=winner,scores=scores)
    p=R/'choice.json'
    if p.exists() and load(p)!=decision: raise ValueError('Seçim değişti.')
    save(p,decision)
    return winner


def test(name,seed,choice):
    from peft import set_peft_model_state_dict
    folder=R/'test'/f'{name}-{seed}'
    if (folder/'result.json').exists(): return
    status(f'Bağımsız test / {name} / {seed}')
    torch.manual_seed(seed)
    if name=='base':
        m=e.model_for(False)
    else:
        settings=G[name] if name in G else G[choice]
        e.C['rank']=settings[2]
        m=e.model_for(True)
        if name=='D0' and seed!=42:
            weights=load(Path('runs')/f'bm25-{seed}'/'last.pt')['weights']
        else:
            weights=load(directory(name,seed)/f'epoch-{settings[3]}'/'adapter.pt')
        result=set_peft_model_state_dict(m,weights)
        assert not result.unexpected_keys and not any('lora_' in k for k in result.missing_keys)
    evaluate(m.cuda(),folder,'test')
    del m
    torch.cuda.empty_cache()


def run():
    global D,torch
    check()
    runner.blocking_wait()
    runner.install_pacing()
    import torch
    from transformers import AutoTokenizer
    e.torch=torch
    torch.set_num_threads(1)
    e.tokenizer=AutoTokenizer.from_pretrained('model',local_files_only=True)
    e.prompt=load(Path('model/config_sentence_transformers.json'))['prompts']['query']
    D=load(R/'split.json')
    evaluate(e.model_for(False).cuda(),R/'base-val','val')
    for name,settings in G.items():
        if name!='D4': train(name,42,settings)
    winner=choose()
    for seed in SEEDS:
        train(winner,seed,G[winner])
        for method in P['controls']:
            train(method,seed,G[winner],method)
    report={}
    for name in ['base','D0',winner,*P['controls']]:
        vals=[]
        for seed in SEEDS:
            e.boundary()
            test(name,seed,winner)
            vals.append(load(R/'test'/f'{name}-{seed}'/'result.json'))
        report[name]={k:[statistics.mean(a[k] for a in vals),statistics.stdev(a[k] for a in vals)] for k in vals[0]}
    save(R/'summary.json',report)
    status('Tamamlandı')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cmd',nargs='?',default='durum',choices=['durum','dur','devam'])
    cmd=parser.parse_args().cmd
    if cmd=='durum': show()
    elif cmd=='dur': e.STOP.touch()
    else:
        with (R/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            e.STOP.unlink(missing_ok=True)
            signal.signal(signal.SIGTERM,e.request_pause)
            signal.signal(signal.SIGINT,e.request_pause)
            try: run()
            except SystemExit as exc:
                status(str(exc))
                if not str(exc).startswith('Duraklatıldı'): raise
