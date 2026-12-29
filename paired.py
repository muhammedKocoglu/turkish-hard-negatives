"""Paired comparisons of the same 500 queries for each seed, in CSV format."""
import csv
import statistics
from pathlib import Path

import experiment as e


def reciprocal(rank):
    return 1/rank if rank <= 10 else 0.0


def changes(reference, current):
    if len(reference) != len(current) or not current:
        raise ValueError('Soru sayıları eşleşmiyor.')
    pairs = list(zip(reference, current))
    out = {}
    for k in [1, 5, 10]:
        gained = sum(old > k >= new for old, new in pairs)
        lost = sum(new > k >= old for old, new in pairs)
        out[f'R{k} yeni'] = gained
        out[f'R{k} kayıp'] = lost
        out[f'R{k} fark'] = (gained-lost)/len(pairs)
    out['MRR@10 fark'] = statistics.mean(reciprocal(b)-reciprocal(a) for a,b in pairs)
    return out


def write_csv(path, rows):
    if rows:
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def main():
    tests = e.load(Path('data/split.json'))['test']
    details = []
    summary = []
    for method,seed in e.JOBS:
        folder = e.directory(method,seed)
        if method == 'base' or not (folder/'result.json').exists():
            continue
        current = e.load(folder/'ranks.json')
        if len(current)!=len(tests):
            raise ValueError(folder)
        for ref in (['base'] if method=='inbatch' else ['base','inbatch']):
            reference = e.load(e.directory(ref,seed)/'ranks.json')
            keys = {'yöntem':method,'tohum':seed,'referans':ref}
            result = {**keys,**changes(reference,current)}
            summary.append(result)
            print(result)
            for i, (old,new) in enumerate(zip(reference,current)):
                q,doc,_ = tests[i]
                details.append({**keys,'soru_index':i,'paragraf_index':doc,
                                'soru':q, 'eski_sıra':old,'yeni_sıra':new,
                                'RR@10 fark':reciprocal(new)-reciprocal(old)})
    write_csv(Path('karsilastirma.csv'),summary)
    write_csv(Path('soru-siralari.csv'),details)


if __name__ == '__main__':
    main()
