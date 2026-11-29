# Recipe: HomeIMG 1.2B from scratch

[Polski](przepis.md)

This page reproduces the HomeIMG main line step by step, from the first training step to
[DanceOPD 5000](https://huggingface.co/cpral/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD5000). It describes exactly what I
did, **mistakes included**: each mistake is marked ⚠ with an explanation of what went wrong and how a later stage fixed
it. To reproduce the released weights faithfully, repeat them. For a better model sooner, follow the hint next to each
one. Side branches (OPD300, DiffusionOPD, weight merges) are left out.

The environment, the model and the general script options are covered in the [training guide](training.md). This page
only lists the stages and their commands.

## Before you start

- **Hardware:** 8× RTX 3090 Ti 24 GB, bf16. All commands assume 8 GPUs in one machine. On GeForce cards every `torchrun`
  is prefixed with `NCCL_P2P_LEVEL=SYS` (see [performance.md](performance.md)), and from stage 2 on with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Time:** about two weeks of pure training on this hardware in total (per-stage times in the table below).
- **Disk:** the FLUX-Reason 256 px latents take ~385 GB, the 64/96/128 px latents a few tens of GB, the original 1024 px
  FLUX-Reason JPEGs for the stages at ≥ 384 px another few hundred GB. Plus checkpoints (each `latest.pt` with the EMA
  and the optimizer state is a dozen-odd GB).
- **Resuming:** every stage resumes with the same command (the same `--out`): the script picks up `latest.pt` and the
  optimizer state by itself. Hyperparameters always come from the command line, not from the checkpoint.
- **`--init X/latest.pt`** loads the previous stage's **EMA weights** and starts at step 0 with a fresh optimizer. That
  is how every stage below hands over to the next.
- **Release names:** `epochNN` is the sum of the denoiser's epochs over all stages (an epoch = 5.88M FLUX-Reason images,
  whatever the resolution).
- **Flags specific to my machine:** `--lm-gpu` (the GPU holding the Poziomka server) and `--skip-gpus` (a card left out)
  were chosen for the temperatures and failures of particular cards. On other hardware they can be dropped.

## Stage map

| # | release | start | resolution | data | length | time |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | IMG-641M-epoch15 | from scratch, 641M | 256 px | FLUX-Reason, EN | 15 epochs | ~2 days |
| 2 | HomeIMG-641M-PL-EN-stage1 | 1 | 256 px | +PL, new TE: Poziomka | 1 epoch (refiner only) | ~2.5 h |
| 3 | HomeIMG-641M-PL-EN-epoch19 | 2 | 256 px | PL/EN | 4 epochs | ~17 h |
| 4 | HomeIMG-1.2B-PL-EN-epoch22 | 3, **6 → 12 blocks** | 256 px | PL/EN | 3 epochs | ~17 h |
| 5 | epoch34 | 4 | 64 px | PL/EN | 12 epochs | – |
| 6 | epoch40 | 5 | 96 px | PL/EN | 6 epochs | ~10 h |
| 7 | epoch43 | 6 | 128 px (RPE-2D) | PL/EN | 3 epochs | – |
| 8 | epoch46 | 7 | 256 px | PL/EN | 3 epochs | ~18 h |
| 9 | epoch47 | 8 | 384 px | FLUX-Reason + **Z-Image** | 1 epoch | ~27 h |
| 10 | epoch47.5 | 9 | 512 px | FLUX-Reason | 0.5 epoch | ~13 h |
| 11 | epoch47.75 | 10 | 1024 px | FLUX-Reason | 0.25 epoch | ~25 h |
| 12 | epoch47.78 | 11 | 1024 px, t-shift 4 | FLUX-Reason | 0.03 epoch | ~3.5 h |
| 13 | epoch49 | 12 | 256/512/1024 px (3:2:1) | FLUX-Reason | 1.22 epochs | ~20 h |
| 14 | epoch49.2 | 13 | 256/512/1024 px (1:1:4) | FLUX-Reason | 0.2 epoch | ~6 h |
| 15 | DanceOPD2048 | 14 | 1024 px | FLUX.2 [klein] teacher | 2048 updates | ~14 h |
| 16 | DanceOPD3652 | 15 | 256/512/1024 px | klein teacher | +1604 | – |
| 17 | DanceOPD5000 | 16 | 256/512/1024 px | klein teacher | +1348 | ~23 h |

## Data

Run every command from the repository root.

**1. FLUX-Reason 256 px latents** (ready-made FLUX.2 latents, 128×16×16 fp16, ~385 GB, 5.88M training images; the last
shard of each subset is held out for validation):
```bash
nice -n 19 ionice -c3 python prepare_data.py convert --out data/aurora_full --download --delete-raw --workers 3 --fraction 1
python prepare_data.py tokenize --data data/aurora_full --encoder slayer149
```

**2. Polish captions.** I translated all English captions with Index-Translate-2B in vLLM (a separate venv `.venv-vllm`,
since vLLM pins its own torch). Quoted text is protected with placeholders; suspicious translations (~0.3%) are replaced
by the English original. First a 10k-caption pilot, then everything on 8 GPUs:
```bash
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python translate_captions.py --data data/aurora_full --pilot 10000
bash translate_tmux.sh   # tmux, one window per GPU: translate_captions.py --data data/aurora_full --rank i --world 8
python export_captions_pl.py --data data/aurora_full --out exports/FLUX-Reason-6M-captions-pl
```
The result is published as [cpral/FLUX-Reason-6M-captions-pl](https://huggingface.co/datasets/cpral/FLUX-Reason-6M-captions-pl),
so this step can be skipped and you can go straight to tokenization.

**3. Poziomka tokens** (English and Polish), needed from stage 2 on:
```bash
python prepare_data.py tokenize --data data/aurora_full --encoder poziomka --workers 16
python prepare_data.py tokenize --data data/aurora_full --encoder poziomka --lang pl --workers 16
```

**4. 64/96/128 px latents** for stages 5–7: the 256 px latent is decoded with the full FLUX.2 decoder, downscaled
(antialiased bicubic) and re-encoded with the FLUX.2 encoder:
```bash
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 prepare_lowres.py --data data/aurora_full --vae FLUX.2-dev-vae --sizes 128 96 64 --batch 32 --compile --out-dir data/aurora_lowres
```

**5. MONET Z-Image** (stage 9 only): 384 px thumbnails and the shortest VLM captions (with "The image shows…" cut off),
translated into Polish as in step 2:
```bash
python prepare_monet.py --source z-image --out data/monet_z_image --workers 8
.venv-vllm/bin/python translate_captions.py --parquet-dir data/monet_z_image --strip-prefix --rank i --world 8   # for i = 0..7, each on its own GPU
python prepare_data.py tokenize-parquet --parquet-dir data/monet_z_image
python prepare_data.py tokenize-parquet --parquet-dir data/monet_z_image --lang pl
python prepare_images.py monet --parquet-dir data/monet_z_image
```
The translations are published as [cpral/MONET-z-image-captions-pl](https://huggingface.co/datasets/cpral/MONET-z-image-captions-pl).

**6. Original FLUX-Reason 1024 px images** (stages 9–17; the images are decoded and VAE-encoded during training), the
captions and tokens from cpral/FLUX-Reason-6M-captions-pl, and before OPD the English captions for the teacher:
```bash
python prepare_images.py flux-reason --out data/flux_reason_1024 --data data/flux_reason_1024 --workers 1
python prepare_data.py tokenize-hf --out data/flux_reason_1024
python prepare_data.py tokenize-hf --out data/flux_reason_1024 --caps-only --workers 16   # before stage 15
```

## Stage 1: 641M from scratch, English (the hero run)

A 2560 × 6-block denoiser (641M), the frozen Slayer149 text encoder with a trainable 35.7M refiner, 256 px latents,
English captions only. t ~ logit-normal(0, 1) without a shift, 10% empty prompts. MuLoCo: 8 replicas averaged every 64
steps. The run went in segments: each one resumes the same `--out` with changed flags.

| steps | batch | Muon lr | `--muon-period` | REPA |
| --- | --- | --- | --- | --- |
| 0–2112 | 4096 | 1e-2 | 3 | iREPA 0.5 until step 1435 |
| 2112–34,944 | 512 | 3e-3 | 3 | off |
| 34,944–45,056 | 1024 | 3e-3 | 3 | iREPA 0.5 until step 44,711 |
| 45,056–48,128 | 4096 | 1e-2 | 1 | REPA 0.5 every 32nd step |
| 48,128–69,888 | 1024 | 3e-3 | 1 | iREPA 0.5 every step |
| 69,888–86,997 | 1024 | 3e-3 | 1 | off |

```bash
# segment 1
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 4096 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --cmuon --muon-period 3 --irepa --repa-weight 0.5 --repa-until 0.2 --gns-every 512 --steps 7178 --out runs/2560x6_hero
# segment 2
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 512 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --irepa --repa-weight 0.5 --repa-until 0.03 --gns-every 512 --steps 42640 --out runs/2560x6_hero
# segment 3
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --irepa --repa-weight 0.5 --repa-until 0.6624 --gns-every 512 --steps 67502 --out runs/2560x6_hero
# segment 4 (⚠ see below)
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 4096 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --cmuon --muon-period 1 --irepa --repa-weight 0.5 --repa-until 1.0 --repa-every 32 --gns-every 512 --eval-every 1024 --log-every 32 --steps 50668 --out runs/2560x6_hero
# segment 5
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --irepa --repa-weight 0.5 --repa-until 1.0 --gns-every 512 --eval-every 2048 --log-every 64 --steps 86997 --out runs/2560x6_hero
# segment 6 (from step 69,888)
NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --irepa --repa-weight 0.5 --repa-until 0.03 --gns-every 512 --eval-every 2048 --log-every 64 --steps 86997 --out runs/2560x6_hero
```
`--repa-until` is a fraction of the segment's `--steps`. Segments 2, 3 and 6 were not preserved in full; they are
reconstructed above from the table and differ from the preserved ones only in the flags it lists.

Release: a WSM mean of the last 4 snapshots (a 12% window):
```bash
python merge.py runs/2560x6_hero --data data/aurora_full
python export.py runs/2560x6_hero/merged.pt exports/IMG-641M-epoch15
```
Result: FD-DINOv2 27.66 (EMA 28.27), val/loss 0.6297. All measurements in [WYNIKI_en.md](../WYNIKI_en.md).

⚠ **Segment 4:** going back to lr 1e-2 at batch 4096 worsened FD-DINOv2 from 33.5 to 43.2, while `val/loss` barely
showed it. The model only recovered after returning to 3e-3 with iREPA. It is better to stay at 3e-3 for the whole run
and to watch FD, not the loss, whenever the lr changes. About 256 steps were also lost at the resume at step 48,128.

## Stage 2: switch the text encoder to Poziomka (refiner only)

Start from the stage-1 EMA weights. Slayer149 is replaced by the frozen
[Poziomka-Baza](https://huggingface.co/cpral/Poziomka-Baza-2026-09-05) (MoE, 16 layers, 8 of 32 active experts, int8
experts) and a new 72.1M refiner (4 blocks, width 1280). The denoiser is frozen; only the refiner trains. From this
stage on half of the captions are Polish (`--pl-prob 0.5`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --te-size poziomka --te-depth 4 --te-quant int8 --ema-cpu --pl-prob 0.5 --init runs/2560x6_hero/latest.pt --freeze-den --batch 1024 --micro-batch 32 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --repa-weight 0 --log-every 64 --eval-every 512 --steps 5743 --out runs/poziomka_stage1
python export.py runs/poziomka_stage1/latest.pt exports/HomeIMG-641M-PL-EN-stage1
```
Result: val/loss 0.6316 (hero run 0.6304): after one epoch the refiner alone nearly catches up with Slayer149.

## Stage 3: the whole model with Poziomka

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train.py --data data/aurora_full --fraction 1 --size 750m --depth 6 --te-size poziomka --te-quant int8 --ema-cpu --pl-prob 0.5 --init runs/poziomka_stage1/latest.pt --batch 1024 --micro-batch 16 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 1 --repa-weight 0 --seed 1 --log-every 64 --eval-every 2048 --keep-every 8192 --steps 22972 --out runs/poziomka_stage2
python merge.py runs/poziomka_stage2 --data data/aurora_full
python export.py runs/poziomka_stage2/merged.pt exports/HomeIMG-641M-PL-EN-epoch19
```
Result (WSM, last 20%): val/loss 0.6277, FD-DINOv2 28.90 in English and 29.29 in Polish. Polish prompts are only
~0.4 FD worse than English ones.

## Stage 4: grow to 1.2B

Start from the stage-3 EMA weights. `--depth 12` appends 6 new blocks with zero output projections, so at the start the
model computes exactly what the 641M one did. From this stage on training runs through `train_pp.py`: 7 GPUs train (each
holds the whole model), the eighth is the Poziomka server for all of them (`--lm-rank`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --lm-rank --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_stage2/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 32872348234 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 8750 --out runs/poziomka_grow12_3ep --pp 1 --microbatches 12 --act-checkpoint selective
python export.py runs/poziomka_grow12_3ep/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch22
```
Result: val/loss 0.6170, FD-DINOv2 (PL) 26.35.

## Stage 5: 64 px

Latents from `data/aurora_lowres/64px`. At 64 px the text is ~70% of the compute, so every GPU runs its own Poziomka
(no `--lm-rank`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 64 --lat-dir data/aurora_lowres/64px --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_grow12_3ep/latest.pt --batch 4096 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 64064 --log-every 64 --eval-every 1024 --ckpt-every 512 --steps 17227 --out runs/poziomka_64px_12ep --pp 1 --microbatches 16 --act-checkpoint selective
```

⚠ **A long low-resolution stage with integer RoPE positions.** After 12 epochs at 64 px the model could no longer
generate 256 px: on a larger grid it repeated the same scene like tiles, because it had not seen RoPE positions beyond
0–3 for a long time. This was only fixed by positions on a shared field of 64 (`--rope-ref 64`) and RPE-2D in stage 7.
Unless you reproduce the weights 1:1, use `--rope-ref 64 --rope-random --micro-cond 256` from the start and do not train
this long at a single low resolution.

## Stage 6: 96 px

The first 2560 steps ran with integer positions (the command without `--rope-ref 64`); I resumed the rest with
`--rope-ref 64`:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 96 --rope-ref 64 --lat-dir data/aurora_lowres/96px --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_64px_12ep/latest.pt --batch 4096 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 96096 --log-every 64 --eval-every 1024 --ckpt-every 512 --steps 8613 --out runs/poziomka_96px_6ep --pp 1 --microbatches 16 --act-checkpoint selective
```
Result: 64 px fine, 128 px with smaller, sometimes duplicated objects, 256 px still unusable.

⚠ **The RoPE scheme changed in the middle of the stage**, plus a resume bug: the bf16 Muon momentum was upcast to fp32 on
loading and the optimizer state stayed on the GPU (fixed in commits `41b2b89` and `e92b143`; current code no longer does
this). When reproducing, just use `--rope-ref 64` from the start.

## Stage 7: 128 px with RPE-2D

New things that stay until the end:
- **RPE-2D** (`--rope-random`): in training every sample draws, per axis, 8 distinct sorted positions of 0–63; at
  sampling the positions are evenly spread over the field of 64;
- **micro-conditioning** (`--micro-cond 256`): the original size, the crop and the target size as 8 numbers added to the
  time embedding (a new MLP with a zero output);
- **crops:** half of the samples are 128 px windows cut out of the 256 px latents (`--crop-res 256 --crop-prob 0.5`), half
  are whole images downscaled to 128 px.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 128 --rope-ref 64 --rope-random --micro-cond 256 --crop-res 256 --crop-prob 0.5 --lat-dir data/aurora_lowres/128px --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_96px_6ep/latest.pt --batch 4096 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 128128 --log-every 64 --eval-every 1024 --ckpt-every 512 --steps 4307 --out runs/poziomka_128px_3ep --pp 1 --microbatches 16 --act-checkpoint selective
```
Result: 256 px coherent again, with small repetitions. (My run was stopped by a full disk at the step-4096 save; I
resumed from the step-3584 checkpoint with the step-4096 optimizer state via `--resume-opt-mismatch`. With free disk
space it is not needed.)

## Stage 8: 256 px

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/aurora_full --fraction 1 --size 750m --depth 12 --res 256 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_128px_3ep/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 256256 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 8750 --out runs/poziomka_256px_3ep --pp 1 --microbatches 12 --act-checkpoint selective
```
Result: val/loss at 256 px 0.6067, the best of all releases (epoch22 had 0.6170). 384 and 512 px coherent.

## Stage 9: 384 px with Z-Image

The first stage on original images: the 1024 px JPEGs are downscaled on the fly and encoded with the FLUX.2 encoder on
every GPU. Data: FLUX-Reason and the MONET Z-Image thumbnails, about half each.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --img-extra data/monet_z_image --img-extra-val 45-0/000005 --val-per-shard --fraction 1 --size 750m --depth 12 --res 384 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_256px_3ep/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 384384 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 5830 --out runs/poziomka_384px_1ep --pp 1 --microbatches 24 --act-checkpoint selective --workers 2
```
Result: val/loss FLUX-Reason 0.582, Z-Image 0.564.

⚠ **Z-Image made the model worse.** Compositions got cleaner, but images softer and less detailed (the Z-Image look
plus 384 px WEBP thumbnails), and 256 px clearly worse than in epoch46. From the next stage on I trained on FLUX-Reason
only. Doing this stage on FLUX-Reason alone is the better choice.

## Stage 10: 512 px, half an epoch

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 512 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_384px_1ep/latest.pt --batch 2016 --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 512512 --log-every 64 --eval-every 512 --ckpt-every 256 --steps 1456 --out runs/poziomka_512px_half --pp 1 --microbatches 48 --act-checkpoint selective --workers 2
```
Result: val/loss at 512 px 0.5546; sharp images, the softness of epoch47 largely gone.

## Stage 11: 1024 px

Batch 126 (~0.5M tokens per step), micro-batch 1. The Poziomka server also VAE-encodes half of the images
(`--vae-on-lm --vae-remote-frac 0.5`).
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --lm-rank 1 --lm-gpu 1 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_512px_half/latest.pt --batch 126 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 102410 --log-every 16 --eval-every 2048 --ckpt-every 256 --steps 11648 --out runs/poziomka_1024px --pp 1 --microbatches 18 --act-checkpoint selective --enc-chunk 2 --workers 1
```
(One of my GPUs started dropping off the PCIe bus during the run, so I finished on 7 processes:
`--nproc_per_node 7 --skip-gpus 0 --microbatches 21`, the same batch.)

⚠ **1024 px without a noise-schedule shift.** Detail improved, but the model forgot 256–512 px and, worse, broke the
high-noise phase (t > 0.9) where, at 4096 tokens, the composition is decided: it started duplicating objects. With
t ~ logit-normal and no shift only ~1.4% of samples land at t > 0.9, and `val/loss` did not catch it (it kept falling).
Diagnosis: sampling the first 5 of 50 steps with epoch47.5 and the rest with this model gives correct images. Above
256 px, train with a shift s ≈ √(tokens / 1024), i.e. s ≈ 2–3 at 1024 px, and do not train long at a single resolution.

## Stage 12: t-shift 4 fix-up

A short continuation with a shift of 4:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --t-shift 4 --lm-rank 1 --lm-gpu 1 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_1024px/latest.pt --batch 126 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 102412 --log-every 16 --eval-every 768 --ckpt-every 256 --steps 1536 --out runs/poziomka_1024px_ts4 --pp 1 --microbatches 18 --act-checkpoint selective --enc-chunk 2 --workers 1
```
Result: less duplication, but not back to the level of epoch47.5.

## Stage 13: mixed resolutions (epoch49)

Every step has 256, 512 and 1024 px in a 3 : 2 : 1 token ratio (per replica 9 × 16 images at 256 px, 6 × 4 at 512 px,
3 × 1 at 1024 px). Each image goes to one resolution at random and is decoded directly at it (JPEG at 1/4, 1/2 or full
scale). The shift depends on the resolution: s = res / 341.33, i.e. 0.75 / 1.5 / 3.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --multi-res 256 512 1024 --multi-res-mbs 9 6 3 --multi-res-mb 16 4 1 --t-shift-ref 341.33 --lm-rank 1 --lm-gpu 1 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_1024px_ts4/latest.pt --batch 1197 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 202611 --log-every 16 --eval-every 1024 --ckpt-every 128 --steps 6016 --out runs/poziomka_multires --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/poziomka_multires/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49
```
That is 6016 × 1197 ≈ 7.2M images (1.22 epochs). (After ~1024 steps a GPU failed again and I finished on 6 replicas:
`--nproc_per_node 7 --skip-gpus 0 --batch 1026 --steps 6848`, which gives the same number of images.)

Result (val/loss): 1024 px 0.5079, 512 px 0.5589, 256 px 0.6210. The low resolutions came back; 1024 px still
sometimes duplicates objects.

## Stage 14: mixed resolutions, more 1024 px (epoch49.2)

A 1 : 1 : 4 token ratio (per replica 4 × 16 images at 256 px, 4 × 4 at 512 px, 16 × 1 at 1024 px) and a larger shift:
s = res / 170.67, i.e. 1.5 / 3 / 6. The goal was to reduce the duplication at 1024 px further.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 7 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --val-per-shard --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --rope-random --micro-cond 256 --multi-res 256 512 1024 --multi-res-mbs 4 4 16 --multi-res-mb 16 4 1 --t-shift-ref 170.67 --lm-rank 1 --lm-gpu 1 --skip-gpus 0 --vae-on-lm --vae-remote-frac 0.5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_multires/latest.pt --batch 576 --no-lr-batch-scaling --diloco 64 --outer-lr 1 --outer-momentum 0 --lr-muon 3e-3 --cmuon --muon-period 3 --repa-weight 0 --ema-cpu --seed 202612 --log-every 16 --eval-every 512 --ckpt-every 128 --merge-every 128 --steps 2048 --out runs/poziomka_multires2 --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/poziomka_multires2/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49.2
```
2048 steps × 576 images ≈ 0.2 epoch. On 8 GPUs (7 replicas): `--nproc_per_node 8 --batch 672` without `--skip-gpus`.
Distillation starts from these weights. Sampling: 1024 px, CFG 3, t-shift 6.

## Stage 15: DanceOPD 2048

On-policy distillation with [FLUX.2 [klein] base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) as
the teacher. The student rolls out its own Euler trajectory from noise (16 steps, no CFG, t-shift 6); from each
trajectory one state (index ⌊16u⌋, u ~ Beta(1, 1), i.e. uniform over the steps) goes to the teacher. The teacher computes
its CFG-4 velocity on the English original of the caption, and the student, which sees the caption in Polish or
English, learns to reproduce it (MSE). The method and its variants: [distillation.md](distillation.md).

Settings: 1024 px, 2048 updates of 48 trajectories, Muon (CMuon) lr 1e-3, MuLoCo every 32 steps,
an int8 teacher; GPU layout: 4 students, 2 dedicated teacher ranks and the Poziomka server, which also runs a teacher.
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 7 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --micro-cond 256 --t-shift 6 --lm-rank 1 --lm-gpu 1 --skip-gpus 0 --dance-opd --dance-beta 1 1 --opd-states 1 --opd-rollout-steps 16 --teacher-ranks 2 --teacher-on-lm --klein-quant int8 --klein black-forest-labs/FLUX.2-klein-base-4B --opd-cfg 4 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka_multires2/latest.pt --batch 48 --microbatches 6 --diloco 32 --outer-lr 1 --outer-momentum 0 --lr-muon 1e-3 --cmuon --muon-period 1 --repa-weight 0 --ema-cpu --seed 7 --log-every 16 --eval-every 0 --ckpt-every 128 --merge-every 96 --steps 2048 --out runs/poziomka49_2_danceopd --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/poziomka49_2_danceopd/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD2048
```
Exported from the EMA. Validation is off: the OPD loss measures agreement with the teacher, not image quality, so I
judge progress by the sample boards.

## Stages 16–17: DanceOPD 3652 and 5000

A continuation of DanceOPD 2048 with two changes:
- **mixed resolutions again:** batch sampling weights 256 : 512 : 1024 = 1 : 1 : 8, shifts 1.5 / 3 / 6, global batches
  960 / 240 / 180 (per-GPU micro-batch 16 / 8 / 2), to recover the 256 and 512 px quality after the 1024-px-only
  distillation;
- **queries shifted towards high noise:** a 20-step grid, index ⌊20q⌋, q ~ Beta(1, 2), i.e. 75% of the queries in the
  first, noisier half of the trajectory. Teacher W8A8 with CFG 5, every update on a fresh batch.

The 1024 px batch started at 60 and I raised it to 180 during stage 16, because the gradient norm exceeded 1 in ~62% of
the updates; the command below already has the final values. Stage 16 is the first 1604 updates (the DanceOPD3652 release), stage 17 resumes the same run for another
1348 (2048 + 2952 = 5000 in total; the DanceOPD5000 release, ~23 h). Exported from the EMA.

Layout: 8 GPUs, 4 students, 3 teacher ranks (klein W8A8) and the Poziomka server on GPU 6. The per-resolution batches
are set directly (`--opd-res-batches 960 240 180`); `--batch 60` is left over from the first version of the
command and no longer sets the batch. The lr is 10% lower than in
stage 15 (Muon 9e-4, AdamW 2.7e-4 and 4.5e-4). The same command leads to DanceOPD3652 (stopped after 1604 updates
and exported) and, after resuming, to DanceOPD5000:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_LEVEL=SYS torchrun --nproc_per_node 8 train_pp.py --data data/flux_reason_1024 --img-dir data/flux_reason_1024 --fraction 1 --size 750m --depth 12 --res 1024 --rope-ref 64 --micro-cond 256 --t-shift 6 --lm-rank 1 --lm-gpu 6 --dance-opd --dance-beta 1 2 --opd-states 1 --opd-rollout-steps 20 --opd-reuse 1 --opd-resolutions 256 512 1024 --opd-res-weights 1 1 8 --opd-res-batches 960 240 180 --opd-token-batch --opd-res-mb 16 8 2 --opd-res-shifts 1.5 3 6 --opd-parts 5 --opd-balance-rollouts --opd-captions-only --opd-sort-rollouts --teacher-ranks 3 --klein-quant w8a8 --klein black-forest-labs/FLUX.2-klein-base-4B --opd-cfg 5 --muon-momentum-dtype bf16 --te-size poziomka --te-quant int8 --pl-prob 0.5 --init runs/poziomka49_2_danceopd/latest.pt --batch 60 --microbatches 10 --diloco 32 --outer-lr 1 --outer-momentum 0 --lr-muon 9e-4 --lr-adam 2.7e-4 --lr-emb 4.5e-4 --cmuon --muon-period 1 --repa-weight 0 --ema-cpu --seed 87462 --log-every 1 --eval-every 0 --ckpt-every 256 --steps 2952 --out runs/dance2048_multires_fresh_2048 --pp 1 --act-checkpoint selective --enc-chunk 2 --workers 1
python export.py runs/dance2048_multires_fresh_2048/latest.pt exports/HomeIMG-1.2B-PL-EN-epoch49.2-DanceOPD5000
```

## Export and evaluation

Every release is the EMA weights (or `merged.pt` after `merge.py`) exported to the diffusers format:
```bash
python export.py runs/<run>/latest.pt exports/<name>
```
`export.py` stores the training noise-schedule shift in the config, so the Hugging Face pipeline picks it for the
resolution by itself. I compare checkpoints on 22 Polish prompts with four seeds ([evaluation.md](evaluation.md)).
