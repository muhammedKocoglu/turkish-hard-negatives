import json
from pathlib import Path
from prepare import norm, read
from random import Random

def make():
    old=json.loads(Path('data/split.json').read_text())
    used={norm(r[0]) for r in old['train']+old['test']}
    seen=set(map(norm,old['docs']))
    blocked={norm(p) for _,p,_ in read('dev')}
    remaining=[]
    for q,p,a in read('train'):
        if norm(q) in used or norm(p) in blocked: continue
        used.add(norm(q))
        remaining.append((q,p,a))
    fresh=list(dict.fromkeys(norm(p) for _,p,_ in remaining if norm(p) not in seen))
    Random(20261220).shuffle(fresh)
    groups={k:[] for k in fresh}
    for r in remaining:
        if norm(r[1]) in groups: groups[norm(r[1])].append(r)
    held=set()
    def take():
        rows=[]
        while len(rows)<500:
            k=fresh.pop()
            held.add(k)
            rows+=groups[k]
        return rows[:500]
    test=take()
    val=take()
    docs=old['docs'][:old['n']]
    ids={norm(t):i for i,t in enumerate(docs)}
    def encode(rows):
        out=[]
        for q,p,a in rows:
            if norm(p) not in ids:
                ids[norm(p)]=len(docs)
                docs.append(p)
            out.append([q,ids[norm(p)],a])
        return out
    train=old['train']+encode([r for r in remaining if norm(r[1]) not in held][:3000])
    n=len(docs)
    val=encode(val)
    nv=len(docs)
    test=encode(test)
    assert len(train)==5000 and len(set(norm(r[0]) for r in train+val+test+old['test']))==6500
    assert all(r[1]<n for r in train) and all(n<=r[1]<nv for r in val) and all(r[1]>=nv for r in test)
    assert not set(map(norm,docs[n:])) & seen
    result=dict(train=train,val=val,test=test,docs=docs,n=n,nv=nv,n0=old['n'])
    print(len(train),len(val),len(test),n,nv-n,len(docs)-nv)
    return result

if __name__=='__main__':
    Path('ikinci/split.json').write_text(json.dumps(make(),ensure_ascii=False))
