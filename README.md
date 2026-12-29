# Türkçe metin gömme deneyleri

Linux, Python 3.12, NVIDIA CUDA ve x86_pkg_temp sensörü gerekir.

## Kurulum

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.lock
mkdir -p data model
chmod +x proje deney2
```

- [TQuAD v0.1](https://github.com/TQuad/turkish-nlp-qa-dataset) dosyalarını `data/train.json` ve `data/dev.json` olarak kaydedin.
- [ModernBERT-TR](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-embed/tree/855820e0079102805908d60d32cd9fd59c970b80) dosyalarını `SHA256SUMS` listesindeki adlarla `model/` dizinine indirin.

## Hazırlık

```bash
python prepare.py
sha256sum -c SHA256SUMS
python test_project.py
python check_gpu.py
```

## Birinci deney grubu

```bash
./proje pilot
./proje devam
python audit.py
python paired.py
python belirsizlik.py
```

## İkinci deney grubu

İlk grubun kayıtlarını koruyun.

```bash
python split2.py
./deney2 devam
python audit2.py
```

Her iki komut için `durum` ilerlemeyi gösterir. İkinci terminalden `dur` ile duraklatın, `devam` ile sürdürün.

## İsteğe bağlı pilot ölçümleri

İki soruluk gruplarla yapılan ilk pilotu ayrı dizinde çalıştırın.

```bash
(
  cd pilot-arsiv
  ln -s ../data ../model ../SHA256SUMS ../requirements.lock ../prepare.py ../experiment.py .
  python experiment.py pilot
)
python verify_pilot.py
python bench_batch.py
```
