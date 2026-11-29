# Przepis: HomeIMG 1.2B od zera

[English](recipe.md)

Ta strona odtwarza krok po kroku główną linię HomeIMG, od pierwszego kroku treningu do
[DanceOPD 5000](https://huggingface.co/cpral/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD5000). Opisuje dokładnie to, co
zrobiłem, **łącznie z błędami**: każdy błąd jest oznaczony ⚠ i ma obok wyjaśnienie, co poszło nie tak i jak zostało
naprawione w kolejnym etapie. Kto chce wiernie odtworzyć wydane wagi, powinien je powtórzyć. Kto chce lepszy model
szybciej, znajdzie przy nich wskazówkę, co zrobić inaczej. Gałęzie poboczne (OPD300, DiffusionOPD, scalanie wag) są
pominięte.

Środowisko, budowa modelu i ogólne opcje skryptów są opisane w [przewodniku treningu](trening.md). Tu są tylko kolejne
etapy i ich komendy.

## Zanim zaczniesz

- **Sprzęt:** 8× RTX 3090 Ti 24 GB, bf16. Wszystkie komendy zakładają 8 kart w jednej maszynie. Na kartach GeForce
  każde `torchrun` poprzedzam `NCCL_P2P_LEVEL=SYS` (szczegóły w [wydajnosc.md](wydajnosc.md)), a od etapu 2
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Czas:** łącznie ok. 2 tygodnie czystego treningu na tym sprzęcie (czasy etapów w tabeli niżej).
- **Dysk:** latenty 256 px FLUX-Reason ok. 385 GB, latenty 64/96/128 px kilkadziesiąt GB, oryginalne JPEG 1024 px
  FLUX-Reason do etapów ≥ 384 px kolejne kilkaset GB. Do tego checkpointy (każdy `latest.pt` z EMA i stanem
  optymalizatora to kilkanaście GB).
- **Wznawianie:** każdy etap wznawia się tą samą komendą (ten sam `--out`): skrypt sam podejmuje `latest.pt` i stan
  optymalizatora. Hiperparametry zawsze pochodzą z linii poleceń, nie z checkpointu.
- **`--init X/latest.pt`** ładuje **wagi EMA** z poprzedniego etapu i zaczyna od kroku 0 z nowym optymalizatorem. Tak
  przechodzi się między wszystkimi etapami poniżej.
- **Nazwy wydań:** `epochNN` to suma epok denoisera ze wszystkich etapów (epoka = 5,88 mln obrazów FLUX-Reason,
  niezależnie od rozdzielczości).
- **Flagi zależne od mojej maszyny:** `--lm-gpu` (na której karcie siedzi serwer Poziomki) i `--skip-gpus` (pominięta
  karta) dobierałem do temperatur i awarii konkretnych kart. Na innym sprzęcie można je pominąć.

## Mapa etapów

| # | wydanie | start | rozdzielczość | dane | długość | czas |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | IMG-641M-epoch15 | od zera, 641M | 256 px | FLUX-Reason, EN | 15 epok | ~2 dni |
| 2 | HomeIMG-641M-PL-EN-stage1 | 1 | 256 px | +PL, nowy TE: Poziomka | 1 epoka (sam refiner) | ~2,5 h |
| 3 | HomeIMG-641M-PL-EN-epoch19 | 2 | 256 px | PL/EN | 4 epoki | ~17 h |
| 4 | HomeIMG-1.2B-PL-EN-epoch22 | 3, **6 → 12 bloków** | 256 px | PL/EN | 3 epoki | ~17 h |
| 5 | epoch34 | 4 | 64 px | PL/EN | 12 epok | – |
| 6 | epoch40 | 5 | 96 px | PL/EN | 6 epok | ~10 h |
| 7 | epoch43 | 6 | 128 px (RPE-2D) | PL/EN | 3 epoki | – |
| 8 | epoch46 | 7 | 256 px | PL/EN | 3 epoki | ~18 h |
| 9 | epoch47 | 8 | 384 px | FLUX-Reason + **Z-Image** | 1 epoka | ~27 h |
| 10 | epoch47.5 | 9 | 512 px | FLUX-Reason | 0,5 epoki | ~13 h |
| 11 | epoch47.75 | 10 | 1024 px | FLUX-Reason | 0,25 epoki | ~25 h |
| 12 | epoch47.78 | 11 | 1024 px, t-shift 4 | FLUX-Reason | 0,03 epoki | ~3,5 h |
| 13 | epoch49 | 12 | 256/512/1024 px (3:2:1) | FLUX-Reason | 1,22 epoki | ~20 h |
| 14 | epoch49.2 | 13 | 256/512/1024 px (1:1:4) | FLUX-Reason | 0,2 epoki | ~6 h |
| 15 | DanceOPD2048 | 14 | 1024 px | nauczyciel FLUX.2 [klein] | 2048 aktualizacji | ~14 h |
| 16 | DanceOPD3652 | 15 | 256/512/1024 px | nauczyciel klein | +1604 | – |
| 17 | DanceOPD5000 | 16 | 256/512/1024 px | nauczyciel klein | +1348 | ~23 h |

## Dane

Wszystkie komendy uruchamiam z katalogu repozytorium.

**1. Latenty FLUX-Reason 256 px** (gotowe latenty FLUX.2, 128×16×16 fp16, ok. 385 GB, 5,88 mln obrazów treningowych;
ostatni shard każdego podzbioru jest walidacją):
```bash
nice -n 19 ionice -c3 python prepare_data.py convert --out data/aurora_full --download --delete-raw --workers 3 --fraction 1
python prepare_data.py tokenize --data data/aurora_full --encoder slayer149
```

**2. Polskie captiony.** Tłumaczę wszystkie angielskie captiony modelem Index-Translate-2B w vLLM (osobny venv
`.venv-vllm`, bo vLLM ma własne wymagania co do wersji torch). Tekst w cudzysłowach chroniony placeholderami, podejrzane
tłumaczenia (~0,3%) zastąpione angielskim oryginałem. Najpierw próba na 10 tys. captionów, potem całość na 8 kartach:
```bash
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python translate_captions.py --data data/aurora_full --pilot 10000
bash translate_tmux.sh   # tmux, jedno okno na kartę: translate_captions.py --data data/aurora_full --rank i --world 8
python export_captions_pl.py --data data/aurora_full --out exports/FLUX-Reason-6M-captions-pl
```
Wynik jest opublikowany jako [cpral/FLUX-Reason-6M-captions-pl](https://huggingface.co/datasets/cpral/FLUX-Reason-6M-captions-pl),
więc ten krok można pominąć i od razu przejść do tokenizacji.

**3. Tokeny Poziomki** (po angielsku i po polsku), potrzebne od etapu 2:
```bash
python prepare_data.py tokenize --data data/aurora_full --encoder poziomka --workers 16
python prepare_data.py tokenize --data data/aurora_full --encoder poziomka --lang pl --workers 16
```

**4. Latenty 64/96/128 px** do etapów 5–7: dekodowanie latentu 256 px pełnym dekoderem FLUX.2, zmniejszenie (bicubic
z antyaliasingiem) i ponowne kodowanie enkoderem FLUX.2:
```bash
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 prepare_lowres.py --data data/aurora_full --vae FLUX.2-dev-vae --sizes 128 96 64 --batch 32 --compile --out-dir data/aurora_lowres
```

**5. MONET Z-Image** (tylko etap 9): miniatury 384 px i najkrótsze opisy VLM (z obciętym „The image shows…”),
przetłumaczone na polski tak jak w kroku 2:
```bash
python prepare_monet.py --source z-image --out data/monet_z_image --workers 8
.venv-vllm/bin/python translate_captions.py --parquet-dir data/monet_z_image --strip-prefix --rank i --world 8   # dla i = 0..7, każde na swojej karcie
python prepare_data.py tokenize-parquet --parquet-dir data/monet_z_image
python prepare_data.py tokenize-parquet --parquet-dir data/monet_z_image --lang pl
python prepare_images.py monet --parquet-dir data/monet_z_image
```
Tłumaczenia są opublikowane jako [cpral/MONET-z-image-captions-pl](https://huggingface.co/datasets/cpral/MONET-z-image-captions-pl).

**6. Oryginalne obrazy FLUX-Reason 1024 px** (etapy 9–17; obrazy są dekodowane i kodowane VAE w trakcie treningu),
captiony i tokeny z cpral/FLUX-Reason-6M-captions-pl, a przed OPD jeszcze angielskie captiony dla nauczyciela:
```bash
python prepare_images.py flux-reason --out data/flux_reason_1024 --data data/flux_reason_1024 --workers 1
python prepare_data.py tokenize-hf --out data/flux_reason_1024
python prepare_data.py tokenize-hf --out data/flux_reason_1024 --caps-only --workers 16   # przed etapem 15
```

## Etap 1: 641M od zera, po angielsku (hero run)

Denoiser 2560 × 6 bloków (641M), zamrożony text encoder Slayer149 z trenowalnym refinerem 35,7M, latenty 256 px, same
angielskie captiony. t ~ logit-normal(0, 1) bez przesunięcia, 10% pustych promptów. MuLoCo: 8 replik uśrednianych co 64
kroki. Trening szedł odcinkami: każdy to wznowienie tego samego `--out` ze zmienionymi flagami.

| kroki | batch | lr Muon | `--muon-period` | REPA |
| --- | --- | --- | --- | --- |
| 0–2112 | 4096 | 1e-2 | 3 | iREPA 0,5 do kroku 1435 |
| 2112–34 944 | 512 | 3e-3 | 3 | wyłączone |
| 34 944–45 056 | 1024 | 3e-3 | 3 | iREPA 0,5 do kroku 44 711 |
| 45 056–48 128 | 4096 | 1e-2 | 1 | REPA 0,5 co 32. krok |
| 48 128–69 888 | 1024 | 3e-3 | 1 | iREPA 0,5 co krok |
| 69 888–86 997 | 1024 | 3e-3 | 1 | wyłączone |

```bash
# odcinek 1
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 4096 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --cmuon --muon-period 3 --irepa --repa-weight 0.5 --repa-until 0.2 --gns-every 512 --steps 7178 --out runs/2560x6_hero
# odcinek 2
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 512 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --irepa --repa-weight 0.5 --repa-until 0.03 --gns-every 512 --steps 42640 --out runs/2560x6_hero
# odcinek 3
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --irepa --repa-weight 0.5 --repa-until 0.6624 --gns-every 512 --steps 67502 --out runs/2560x6_hero
# odcinek 4 (⚠ patrz niżej)
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 4096 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --cmuon --muon-period 1 --irepa --repa-weight 0.5 --repa-until 1.0 --repa-every 32 --gns-every 512 --eval-every 1024 --log-every 32 --steps 50668 --out runs/2560x6_hero
# odcinek 5
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --irepa --repa-weight 0.5 --repa-until 1.0 --gns-every 512 --eval-every 2048 --log-every 64 --steps 86997 --out runs/2560x6_hero
# odcinek 6 (od kroku 69 888)
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --irepa --repa-weight 0.5 --repa-until 0.03 --gns-every 512 --eval-every 2048 --log-every 64 --steps 86997 --out runs/2560x6_hero
```
`--repa-until` to ułamek `--steps` danego odcinka. Odcinki 2, 3 i 6 nie zachowały się w pełnej postaci; powyżej są
odtworzone z tabeli i różnią się od zachowanych tylko flagami z tabeli.

Wydanie: średnia WSM z 4 ostatnich snapshotów (okno 12%):
```bash
python merge.py runs/2560x6_hero --data data/aurora_full
python export.py runs/2560x6_hero/merged.pt exports/IMG-641M-epoch15
```
Wynik: FD-DINOv2 27,66 (EMA 28,27), val/loss 0,6297. Pełna tabela pomiarów w [WYNIKI.md](../WYNIKI.md).

⚠ **Odcinek 4:** powrót do lr 1e-2 przy batchu 4096 pogorszył FD-DINOv2 z 33,5 do 43,2, a `val/loss` prawie tego nie
pokazała. Model wrócił do formy dopiero po zejściu do 3e-3 z iREPA. Lepiej zostać przy 3e-3 przez cały trening i przy
każdej zmianie lr patrzeć na FD, nie na stratę. Przy wznowieniu w kroku 48 128 przepadło też ok. 256 kroków.

## Etap 2: zmiana text encodera na Poziomkę (sam refiner)

Start z wag EMA etapu 1. Slayer149 zastępuję zamrożoną [Poziomką-Bazą](https://huggingface.co/cpral/Poziomka-Baza-2026-09-05)
(MoE 16 warstw, 8 z 32 aktywnych ekspertów, eksperci w int8) i nowym refinerem 72,1M (4 bloki, szerokość 1280).
Denoiser jest zamrożony, uczy się tylko refiner. Od tego etapu połowa captionów jest po polsku (`--pl-prob 0.5`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --te-size poziomka --te-depth 4 --te-quant int8 --ema-cpu --pl-prob 0.5 --init runs/2560x6_hero/latest.pt --freeze-den --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --repa-weight 0 --log-every 64 --eval-every 512 --steps 5743 --out runs/poziomka_stage1
python export.py runs/poziomka_stage1/latest.pt exports/HomeIMG-641M-PL-EN-stage1
```
Wynik: val/loss 0,6316 (hero run 0,6304): po jednej epoce sam refiner prawie dogania Slayer149.

## Etap 3: cały model z Poziomką

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --te-size poziomka --te-quant int8 --ema-cpu --pl-prob 0.5 --init runs/poziomka_stage1/latest.pt --batch 1024 --micro-batch 16 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --repa-weight 0 --seed 1 --log-every 64 --eval-every 2048 --keep-every 8192 --steps 22972 --out runs/poziomka_stage2
python merge.py runs/poziomka_stage2 --data data/aurora_full
python export.py runs/poziomka_stage2/merged.pt exports/HomeIMG-641M-PL-EN-epoch19
```
Wynik (WSM, ostatnie 20%): val/loss 0,6277, FD-DINOv2 28,90 po angielsku i 29,29 po polsku. Polskie prompty są tylko
o ~0,4 FD gorsze od angielskich.

## Etap 4: dobudowa do 1.2B

Start z wag EMA etapu 3. `--depth 12` dokłada 6 nowych bloków z zerowymi projekcjami wyjściowymi, więc na starcie model
liczy dokładnie to samo co 641M. Od tego etapu trening idzie przez `train_pp.py`: 7 kart trenuje (każda cały model),
ósma jest serwerem Poziomki dla wszystkich (`--lm-rank`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --lm-rank --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_stage2/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 32872348234 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 8750 --out runs/poziomka_grow12_3ep --pp 1 --microbatches 12 --act-checkpoint selective
python export.py runs/poziomka_grow12_3ep/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch22
```
Wynik: val/loss 0,6170, FD-DINOv2 (PL) 26,35.

## Etap 5: 64 px

Latenty z `data/aurora_lowres/64px`. Na 64 px tekst to ok. 70% obliczeń, więc każda karta liczy własną Poziomkę (bez
`--lm-rank`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 64 --lat-dir data/aurora_lowres/64px --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_grow12_3ep/latest.pt --batch 4096 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 64064 --log-every 64 --eval-every 1024 --ckpt-every 512 --steps 17227 --out runs/poziomka_64px_12ep --pp 1 --microbatches 16 --act-checkpoint selective
```

⚠ **Długi etap w niskiej rozdzielczości z całkowitymi pozycjami RoPE.** Po 12 epokach w 64 px model przestał generować
256 px: przy większej siatce powtarzał tę samą scenę jak kafelki, bo pozycje RoPE poza 0–3 widział ostatni raz dawno.
Naprawiły to dopiero pozycje na wspólnym polu 64 (`--rope-ref 64`) i RPE-2D w etapie 7. Kto nie odtwarza wag 1:1,
powinien od początku używać `--rope-ref 64 --rope-random --micro-cond 256` i nie trenować tak długo w jednej niskiej
rozdzielczości.

## Etap 6: 96 px

Pierwsze 2560 kroków szło z całkowitymi pozycjami (komenda bez `--rope-ref 64`), resztę wznowiłem z `--rope-ref 64`:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 96 --rope-ref 64 --lat-dir data/aurora_lowres/96px --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_64px_12ep/latest.pt --batch 4096 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 96096 --log-every 64 --eval-every 1024 --ckpt-every 512 --steps 8613 --out runs/poziomka_96px_6ep --pp 1 --microbatches 16 --act-checkpoint selective
```
Wynik: 64 px poprawne, 128 px z mniejszymi, czasem zdublowanymi obiektami, 256 px dalej nie nadaje się do użytku.

⚠ **Zmiana schematu RoPE w połowie etapu** i błąd przy wznowieniu: bf16 momentum Muona było po wczytaniu podnoszone do
fp32, a stan optymalizatora zostawał na GPU (naprawione w kodzie w commitach `41b2b89` i `e92b143`, aktualny kod już tego
nie robi). Przy odtwarzaniu wystarczy od razu `--rope-ref 64`.

## Etap 7: 128 px z RPE-2D

Nowości, które zostają już do końca:
- **RPE-2D** (`--rope-random`): w treningu każda próbka losuje dla każdej osi 8 różnych posortowanych pozycji z 0–63,
  przy generowaniu pozycje są równomierne na polu 64;
- **mikro-warunkowanie** (`--micro-cond 256`): oryginalny rozmiar, wycinek i rozmiar docelowy jako 8 liczb dodanych do
  embeddingu czasu (nowe MLP z zerowym wyjściem);
- **wycinki:** połowa próbek to okna 128 px wycięte z latentów 256 px (`--crop-res 256 --crop-prob 0.5`), połowa to całe
  obrazy zmniejszone do 128 px.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 128 --rope-ref 64 --rope-random --micro-cond 256 --crop-res 256 --crop-prob 0.5 --lat-dir data/aurora_lowres/128px --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_96px_6ep/latest.pt --batch 4096 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 128128 --log-every 64 --eval-every 1024 --ckpt-every 512 --steps 4307 --out runs/poziomka_128px_3ep --pp 1 --microbatches 16 --act-checkpoint selective
```
Wynik: 256 px znów spójne, z drobnymi powtórzeniami. (Mój przebieg przerwał pełny dysk przy zapisie w kroku 4096;
wznowiłem z checkpointu 3584 i stanu optymalizatora 4096 flagą `--resume-opt-mismatch`. Przy wolnym dysku nie jest
potrzebna.)

## Etap 8: 256 px

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 256 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_128px_3ep/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 256256 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 8750 --out runs/poziomka_256px_3ep --pp 1 --microbatches 12 --act-checkpoint selective
```
Wynik: val/loss w 256 px 0,6067, najlepsza ze wszystkich wydań (epoch22 miał 0,6170). 384 i 512 px spójne.

## Etap 9: 384 px z Z-Image

Pierwszy etap na oryginalnych obrazach: JPEG 1024 px zmniejszane w locie i kodowane enkoderem FLUX.2 na każdej karcie.
Dane: FLUX-Reason i miniatury MONET Z-Image mniej więcej po połowie.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --img-extra data/monet_z_image --img-extra-val 45-0/000005 --val-per-shard --fraction 1 --size 750m --depth 12 --res 384 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_256px_3ep/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 384384 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 5830 --out runs/poziomka_384px_1ep --pp 1 --microbatches 24 --act-checkpoint selective --workers 2
```
Wynik: val/loss FLUX-Reason 0,582, Z-Image 0,564.

⚠ **Z-Image pogorszył model.** Kompozycje stały się czystsze, ale obrazy bardziej miękkie i mniej szczegółowe (styl
Z-Image plus miniatury 384 px WEBP), a 256 px wyraźnie gorsze niż w epoch46. Od następnego etapu trenuję już tylko na
FLUX-Reason. Lepiej ten etap zrobić na samym FLUX-Reason.

## Etap 10: 512 px, pół epoki

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 512 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_384px_1ep/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 512512 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 1456 --out runs/poziomka_512px_half --pp 1 --microbatches 48 --act-checkpoint selective --workers 2
```
Wynik: val/loss w 512 px 0,5546, obrazy ostre, miękkość z epoch47 w dużej mierze zniknęła.

## Etap 11: 1024 px

Batch 126 (ok. 0,5 mln tokenów na krok), mikro-batch 1. Serwer Poziomki koduje też połowę obrazów VAE
(`--vae-on-lm --vae-remote-frac 0.5`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --lm-gpu 1 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_512px_half/latest.pt --batch 126 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 102410 --log-every 16 --eval-every 2048 --ckpt-every 256 --steps 11648 --out runs/poziomka_1024px --pp 1 --microbatches 18 --act-checkpoint selective --enc-chunk 2 --workers 1
```
(U mnie w trakcie zaczęła wypadać z szyny PCIe jedna karta, więc resztę dokończyłem na 7 procesach:
`--nproc_per_node 7 --skip-gpus 0 --microbatches 21`, ten sam batch.)

⚠ **1024 px bez przesunięcia harmonogramu szumu.** Detal się poprawił, ale model zapomniał 256–512 px i, co gorsze,
zepsuł fazę wysokiego szumu (t > 0,9), w której przy 4096 tokenach ustala się kompozycja: zaczął dublować obiekty. Przy
t ~ logit-normal bez przesunięcia tylko ~1,4% próbek trafia w t > 0,9, a `val/loss` tego nie wyłapała (malała). Diagnoza:
generowanie, w którym 5 pierwszych z 50 kroków liczy epoch47.5, a resztę ten model, daje poprawne obrazy. Przy
rozdzielczościach powyżej 256 px trzeba trenować z przesunięciem s ≈ √(tokeny / 1024), czyli s ≈ 2–3 przy 1024 px,
i nie trenować długo w jednej rozdzielczości.

## Etap 12: poprawka t-shift 4

Krótki dotrening z przesunięciem 4:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --t-shift 4 --lm-rank 1 --lm-gpu 1 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_1024px/latest.pt --batch 126 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 102412 --log-every 16 --eval-every 768 --ckpt-every 256 --steps 1536 --out runs/poziomka_1024px_ts4 --pp 1 --microbatches 18 --act-checkpoint selective --enc-chunk 2 --workers 1
```
Wynik: mniej dublowania, ale nie do poziomu epoch47.5.

## Etap 13: mieszane rozdzielczości (epoch49)

W każdym kroku 256, 512 i 1024 px w proporcji tokenów 3 : 2 : 1 (na replikę 9 × 16 obrazów 256 px, 6 × 4 obrazy 512 px,
3 × 1 obraz 1024 px). Każdy obraz trafia losowo do jednej rozdzielczości i jest dekodowany od razu w niej (JPEG w 1/4,
1/2 lub pełnej skali). Przesunięcie zależy od rozdzielczości: s = res / 341,33, czyli 0,75 / 1,5 / 3.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --multi-res 256 512 1024 --multi-res-mbs 9 6 3 --multi-res-mb 16 4 1 --t-shift-ref 341.33 --lm-rank 1 --lm-gpu 1 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_1024px_ts4/latest.pt --batch 1197 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 202611 --log-every 16 --eval-every 1024 --ckpt-every 128 --steps 6016 --out runs/poziomka_multires --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/poziomka_multires/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49
```
To 6016 × 1197 ≈ 7,2 mln obrazów (1,22 epoki). (U mnie po ~1024 krokach znowu zawiodła karta i resztę dokończyłem na
6 replikach: `--nproc_per_node 7 --skip-gpus 0 --batch 1026 --steps 6848`, co daje tę samą liczbę obrazów.)

Wynik (val/loss): 1024 px 0,5079, 512 px 0,5589, 256 px 0,6210. Niskie rozdzielczości wróciły, 1024 px dalej
czasem dubluje obiekty.

## Etap 14: mieszane rozdzielczości, więcej 1024 px (epoch49.2)

Proporcja tokenów 1 : 1 : 4 (na replikę 4 × 16 obrazów 256 px, 4 × 4 obrazy 512 px, 16 × 1 obraz 1024 px) i większe
przesunięcie: s = res / 170,67, czyli 1,5 / 3 / 6. Celem było dalsze ograniczenie dublowania przy 1024 px.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 7 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --multi-res 256 512 1024 --multi-res-mbs 4 4 16 --multi-res-mb 16 4 1 --t-shift-ref 170.67 --lm-rank 1 --lm-gpu 1 --skip-gpus 0 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_multires/latest.pt --batch 576 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 202612 --log-every 16 --eval-every 512 --ckpt-every 128 --merge-every 128 --steps 2048 --out runs/poziomka_multires2 --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/poziomka_multires2/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49.2
```
2048 kroków × 576 obrazów ≈ 0,2 epoki. Na 8 kartach (7 replik): `--nproc_per_node 8 --batch 672` bez `--skip-gpus`.
Od tych wag zaczyna się destylacja. Generowanie: 1024 px, CFG 3, t-shift 6.

## Etap 15: DanceOPD 2048

On-policy distillation z nauczycielem [FLUX.2 [klein] base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B).
Uczeń generuje własną trajektorię Eulera od szumu (16 kroków, bez CFG, t-shift 6), z każdej trajektorii jeden stan
(indeks ⌊16u⌋, u ~ Beta(1, 1), czyli równomiernie po krokach) trafia do nauczyciela. Nauczyciel liczy prędkość z CFG 4
na angielskim oryginale captionu, a uczeń, który widzi caption po polsku albo po angielsku, uczy się ją odtworzyć (MSE).
Opis metody i jej wariantów: [destylacja.md](destylacja.md).

Ustawienia: 1024 px, 2048 aktualizacji po 48 trajektorii, Muon (CMuon) lr 1e-3, MuLoCo co 32 kroki,
nauczyciel w int8; układ kart: 4 uczniów, 2 osobne ranki nauczyciela i serwer Poziomki, który też liczy nauczyciela.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 7 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --micro-cond 256 --t-shift 6 --lm-rank 1 --lm-gpu 1 --skip-gpus 0 --dance-opd --dance-beta 1 1 --opd-states 1 --opd-rollout-steps 16 --teacher-ranks 2 --teacher-on-lm --klein-quant int8 --klein black-forest-labs/FLUX.2-klein-base-4B --opd-cfg 4 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_multires2/latest.pt --batch 48 --microbatches 6 --diloco 32 --outer-lr 1 --outer-momentum 0 --lr-muon 1e-3 --cmuon --muon-period 1 --repa-weight 0 --ema-cpu --seed 7 --log-every 16 --eval-every 0 --ckpt-every 128 --merge-every 96 --steps 2048 --out runs/poziomka49_2_danceopd --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/poziomka49_2_danceopd/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD2048
```
Eksport z EMA. Ewaluacja na zbiorze walidacyjnym jest wyłączona: strata OPD mierzy zgodność z nauczycielem, a nie
jakość obrazów, więc postęp oceniam po planszach.

## Etapy 16–17: DanceOPD 3652 i 5000

Kontynuacja DanceOPD 2048 z dwiema zmianami:
- **mieszane rozdzielczości z powrotem:** wagi losowania batcha 256 : 512 : 1024 = 1 : 1 : 8, przesunięcie 1,5 / 3 / 6,
  globalne batche 960 / 240 / 180 (mikro-batch na kartę 16 / 8 / 2), żeby odzyskać jakość 256 i 512 px po destylacji
  tylko w 1024 px;
- **zapytania przesunięte w stronę wysokiego szumu:** siatka 20 kroków, indeks ⌊20q⌋, q ~ Beta(1, 2), czyli 75% zapytań
  w pierwszej, bardziej zaszumionej połowie trajektorii. Nauczyciel W8A8 z CFG 5, każda aktualizacja na świeżym batchu.

Batch 1024 px był na początku 60 i podniosłem go w trakcie etapu 16 do 180, bo norma gradientu przekraczała 1 w ~62%
aktualizacji; komenda niżej ma już wartości końcowe.
Etap 16 to pierwsze 1604 aktualizacje (wydanie DanceOPD3652), etap 17 to wznowienie tego samego przebiegu o kolejne 1348
(razem 2048 + 2952 = 5000; wydanie DanceOPD5000, ok. 23 h). Eksport z EMA.

Układ: 8 kart, 4 uczniów, 3 ranki nauczyciela (klein W8A8) i serwer Poziomki na GPU 6. Batche rozdzielczości są
zadane wprost (`--opd-res-batches 960 240 180`); `--batch 60` zostało z pierwszej wersji komendy i nie wyznacza już
batcha. Lr jest o 10% niższy niż w etapie 15
(Muon 9e-4, AdamW 2,7e-4 i 4,5e-4). Ta sama komenda prowadzi do DanceOPD3652 (zatrzymane po 1604 aktualizacjach i
wyeksportowane) i, po wznowieniu, do DanceOPD5000:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --micro-cond 256 --t-shift 6 --lm-rank 1 --lm-gpu 6 --dance-opd --dance-beta 1 2 --opd-states 1 --opd-rollout-steps 20 --opd-reuse 1 --opd-resolutions 256 512 1024 --opd-res-weights 1 1 8 --opd-res-batches 960 240 180 --opd-token-batch --opd-res-mb 16 8 2 --opd-res-shifts 1.5 3 6 --opd-parts 5 --opd-balance-rollouts --opd-captions-only --opd-sort-rollouts --teacher-ranks 3 --klein-quant w8a8 --klein black-forest-labs/FLUX.2-klein-base-4B --opd-cfg 5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka49_2_danceopd/latest.pt --batch 60 --microbatches 10 --diloco 32 --outer-lr 1 --outer-momentum 0 --lr-muon 9e-4 --lr-adam 2.7e-4 --lr-emb 4.5e-4 --cmuon --muon-period 1 --repa-weight 0 --ema-cpu --seed 87462 --log-every 1 --eval-every 0 --ckpt-every 256 --steps 2952 --out runs/dance2048_multires_fresh_2048 --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/dance2048_multires_fresh_2048/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD5000
```

## Eksport i ocena

Każde wydanie to wagi EMA (albo `merged.pt` po `merge.py`) wyeksportowane do formatu diffusers:
```bash
python export.py runs/<run>/latest.pt exports/<nazwa>
```
`export.py` zapisuje w konfiguracji przesunięcie harmonogramu z treningu, więc pipeline z Hugging Face sam dobiera je do
rozdzielczości. Porównania między checkpointami robię na 22 polskich promptach z czterema seedami
([ewaluacja.md](ewaluacja.md)).
