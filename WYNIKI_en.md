# FD-DINOv2 results

[Polski](WYNIKI.md)

Measurement: `fid_eval.py` / `train.py --fid-every` (`aurora/fid.py`). 4096 validation prompts (the first caption of each
of the 4096 images from the 4 validation shards), 50 Euler steps, CFG 3.0, seed 0, CLS features of DINOv2-B/14 with
registers (`vit_base_patch14_reg4_dinov2.lvd142m`), reference = the real validation latents through the same FLUX.2
decoder. Lower = better. The numbers are comparable only within this configuration (not with FD-DINOv2 from papers: a
different encoder, a different dataset, 4096 instead of 50k samples). In-loop and offline measurements agree (36.53 vs
36.51 for step 48,128).

## Released models

| model | denoiser | training images | weights | FD-DINOv2 |
|---|---|---|---|---|
| IMG-50M (`runs/muloco50m_2026_10_30_1/merged.pt`) | 50M, 13m TE from scratch | 63.4M | WSM | 69.61 |
| IMG-253M (`runs/253m_slayer_repa/latest.pt`) | 253M, Slayer149 | 29.4M | EMA | 37.64 |
| IMG-641M-epoch10.8 (`runs/2560x6_hero`, step 62,720) | 641M (2560×6), Slayer149 + 1280 refiner | 63.3M | EMA | 29.50 |

## Hero run 2560×6 (`runs/2560x6_hero`, 5.88M images per epoch)

Segments (resumed from a checkpoint, the data continuing from the same image):

| steps | batch | Muon lr | REPA |
|---|---|---|---|
| 0 – 2,112 | 4096 | 1e-2 | iREPA 0.5 every step until 1,435 |
| 2,112 – 34,944 | 512 | 3e-3 | off |
| 34,944 – 45,056 | 1024 | 3e-3 | iREPA 0.5 every step until 44,711 |
| 45,056 – 48,128 | 4096 | 1e-2 | REPA 0.5 every 32 steps |
| 48,128 – 69,888 | 1024 | 3e-3 | iREPA 0.5 every step |
| 69,888 – 86,997 | 1024 | 3e-3 | off |

| step | images | epochs | weights | FD-DINOv2 |
|---|---|---|---|---|
| 4,288 | 9.76M | 1.66 | EMA | 53.54 |
| 8,576 | 11.96M | 2.03 | EMA | 48.25 |
| 12,864 | 14.16M | 2.41 | EMA | 44.82 |
| 17,152 | 16.35M | 2.78 | EMA | 42.28 |
| 21,440 | 18.55M | 3.15 | EMA | 40.17 |
| 25,728 | 20.74M | 3.53 | EMA | 38.55 |
| 30,016 | 22.94M | 3.90 | EMA | 37.05 |
| 34,304 | 25.13M | 4.27 | EMA | 36.18 |
| 34,560 | 25.26M | 4.30 | raw (merge/) | 38.80 |
| 40,704 | 31.36M | 5.33 | EMA | 33.47 |
| 46,080 | 40.01M | 6.80 | EMA | 43.15 |
| 48,128 | 48.40M | 8.23 | EMA | 36.51 |
| 60,928 | 61.51M | 10.46 | EMA | 29.80 |
| 62,720 | 63.34M | 10.77 | EMA | 29.50 |
| 69,632 | 70.42M | 11.98 | EMA | 28.99 |
| 86,997 (end) | 88.20M | 15.00 | EMA | 28.27 |
| 86,997 (end) | 88.20M | 15.00 | WSM mean, 12% window (`merged.pt`, snapshots 77,440 / 80,960 / 84,480 / 86,997) | **27.66** |

Conclusions:
- The lr jump 3e-3 → 1e-2 (step 45,056) worsened FD from 33.5 to 43.2; after going back to 3e-3 with iREPA it dropped
  quickly to 29.5. `val/loss` barely showed it: when changing the lr, watch FD.
- iREPA at lr 3e-3 did not hurt in the middle of training (contrary to HASTE), if anything it helped (40,704: ~0.5
  better than the trend without REPA). Around step 69k the `repa` loss saturated (-0.735) and REPA was switched off.
- EMA ~2.6 points better than the raw weights (34,304 vs 34,560).
- At the end WSM beat EMA: FD 27.66 vs 28.27, `val/loss` 0.62974 vs 0.63035 (raw from the last step 0.63292).
  `merge.py` (6 snapshots every 3,520 steps from the segment without REPA): the best is WSM mean with a 12% window
  (4 ckpt); 8–12% windows beat 4% and 20%; the mean schedule > cosine > 1-sqrt; QAM did not beat WSM with such short
  windows (≤6 ckpt).
- After REPA was switched off (69,888) the EMA `val/loss` dropped ~4× faster than in the last segment with iREPA.
- At a similar number of images: 641M ~33.5 (31.4M images) vs IMG-253M 37.6 (29.4M); IMG-50M at 63.4M images 69.6.

EMA `val/loss` (the same set, fixed t and noise): 0.7107 (1,536) → 0.6531 (34,816) → 0.6431 (49,152) → 0.6378 (61,440)
→ 0.6365 (69,632) → 0.6327 (75,776) → 0.6303 (86,997). For comparison IMG-50M (EMA) 0.7030.

## HomeIMG-641M-PL: Poziomka as the text encoder (stage 1 + stage 2)

Start: the denoiser from the hero run (EMA, step 86,997). Text encoder: the frozen cpral/Poziomka-Baza (16 layers, 8 of
32 experts active, int8 experts) + a new 1280 × 4 refiner (72.1M). 50% of captions in Polish (`--pl-prob 0.5`).
- Stage 1: frozen denoiser, only the refiner trained, 1 epoch (5,743 steps × 1024), ~650 img/s.
- Stage 2: the whole model, 4 epochs (22,972 steps × 1024), micro-batch 16, ~385 img/s, `--seed 1`.

| model | val/loss | FD-DINOv2 (EN prompts) | FD-DINOv2 (PL prompts) |
| --- | --- | --- | --- |
| hero run, Slayer149 (EMA) | 0.6304 | 28.27 | – |
| hero run, Slayer149 (WSM) | 0.6297 | 27.66 | – |
| stage 1 (EMA) | 0.6316 | – | – |
| stage 2, EMA | 0.62839 | 29.25 | 29.82 |
| stage 2, WSM mean 20% (5 ckpt) | **0.62768** | 28.90 | 29.29 |

Conclusions:
- val/loss better than in the hero run, but FD-DINOv2 ~1.2 worse (EN); half of the training went to Polish prompts, and
  the refiner + Poziomka trained 5 epochs in total instead of 15.
- Polish prompts only ~0.4–0.6 FD worse than English ones (the same images, the same noise): the model really works
  in Polish.
- WSM again better than EMA (both languages); the longest window (20%) is best, mean > cosine > 1-sqrt, QAM worse.
