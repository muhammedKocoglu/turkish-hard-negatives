import json
import random
import re
from pathlib import Path


def norm(s):
    return ' '.join(re.findall(r'\w+', s.replace('I','ı').replace('İ','i').lower()))


def read(part):
    data = json.loads(Path(f'data/{part}.json').read_text(encoding='utf-8-sig'))
    rows = []
    for article in data['data']:
        for p in article['paragraphs']:
            doc = ' '.join(p['context'].split())
            for item in p['qas']:
                q = ' '.join(item['question'].split())
                answers = sorted({norm(a['text']) for a in item['answers'] if norm(a['text'])})
                if norm(q) and any(a in norm(doc) for a in answers):
                    rows.append((q, doc, answers))
    random.Random(2026).shuffle(rows)
    return rows


def prepare():
    dev = read('dev')
    blocked = {norm(p) for _, p, _ in dev}
    seen = set()
    docs = {}

    def select(rows, count, train):
        out = []
        for q, p, answers in rows:
            key = norm(p)
            if norm(q) in seen or (train and key in blocked):
                continue
            seen.add(norm(q))
            docs.setdefault(key, p)
            out.append([q, key, answers])
            if len(out) == count:
                return out
        raise ValueError('Yeterli benzersiz soru yok')

    test = select(dev, 500, False)
    train = select(read('train'), 2000, True)
    keys = list(dict.fromkeys(r[1] for r in train + test))
    ids = {key: i for i, key in enumerate(keys)}
    for row in train + test:
        row[1] = ids[row[1]]
    n = len({r[1] for r in train})
    assert all(r[1] >= n for r in test)
    data = dict(train=train, test=test, docs=[docs[k] for k in keys], n=n)
    Path('data/split.json').write_text(json.dumps(data, ensure_ascii=False))
    print('Eğitim/test soruları', len(train), len(test), 'Paragraflar', n, len(keys)-n)


if __name__ == '__main__':
    prepare()
