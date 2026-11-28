# Replicating AuroraIMG2-50M-Preview on 8× RTX 3090 Ti

[Polski](PLAN.md)

Goal: train the same recipe from scratch (text encoder 12.6M + DiT, flow matching on FLUX.2 256px latents)
with the hyperparameters from the README. **We start with the 116M version** (`--size 116m`: DiT 768×12 = 103.7M + text encoder 12.6M).
The `--size 50m` version is exactly the published model, useful for a 1:1 comparison.

## 1. What we know about the original (README + `pipeline.py`)

| | |
|---|---|
| Architecture | exactly as in `pipeline.py`: reproduced in `aurora/model.py`, **loads the published weights strict and gives bit-for-bit the same output** (`tests/check_model.py`) |
| Data | `QLNI/FLUX-Reason-6M-flux2-latents`: ~1000 `.npz` shards in 3 subsets (aesthetics-part01/02, imaginative; the "text" subset from the dataset card on HF is not there yet), ~385 GB, ~5.6M images, fp16 latents `(128,16,16)`, already BN-normalized and 2×2-packed |
| Target | velocity `eps - z`, `z_t = (1-t)z + t·eps`, t ~ logit-normal(0,1), MSE |
| CFG | 10% of captions → `[BOS][NULL][EOS]` |
| MLM aux | weight 0.05, every 4th step, 15% masking, head tied to the embedding |
| Optimization (original; for us `--optimizer muon`) | Muon lr 1e-2 / mom 0.95 / 5× NS on hidden matrices; AdamW (0.9, 0.95): embedding 5e-4, the rest 3e-4; WD 0.01 on Muon + in/out proj |
| Schedule (original) | warmup 2%, cosine to 0, clip 1.0, bf16 autocast, `torch.compile`. **Our default: warmup 2% + constant lr** |
| EMA | 0.9995 with warmup, the EMA weights are released |
| Budget | 247 805 steps × batch 256 = 63.4M samples (~11 epochs), 10 h on 1× RTX PRO 6000 |

### What the README does not say (my assumptions, easy to change)
- **Initialization**: normal(std = fan_in^-0.5); zeros on `ada`, `mod_table`, residual outputs
  (`attn.out`, `cross.out`, `mlp.out_proj`) and `patch_out`. Then "every block starts as the identity", as in the README.
- **Muon**: Keller Jordan's variant (Nesterov, scale `sqrt(max(1, rows/cols))`, decoupled WD). The fused `qkv` is treated as one matrix.
- **AdamW split**: `patch_in`/`patch_out`/`time_mlp`/`ada` = "input/output projections" (with WD),
  norms / `mod_table` / biases without WD.
- **MLM**: we mask only regular tokens (id > 5), always `[MASK]` (no 80/10/10), on captions before the CFG drop.
- **Tokenizer**: we use the published `tokenizer.json`. It was trained on the same captions, so it gives the same
  result as training our own BPE, and it is simpler.
- **Hold-out**: the last shard of each subset (currently 3 shards), 4096 images from them for val. The same shards are always
  downloaded, also with `--fraction`, so `val/loss` from training on 10% and on the full set can be compared.
- **EMA warmup**: `decay = min(0.9995, (1+step)/(10+step))`.

## 2. Simplifications for 8× 3090 Ti

**Muon on 8 cards: plain DDP + Muon split across ranks.** The whole model fits on every card, so there is no FSDP/ZeRO:
- DDP all-reduces the gradients. Then, for each group of same-shape matrices: every rank updates the momentum
  of all of them (cheap; optimizer state is identical everywhere, so a checkpoint from rank 0 is enough), **computes Newton-Schulz
  only for its own slice of the group, in a single batched call**, and the bf16 updates are gathered with all_gather.
- The first version (every rank computes everything, matrix by matrix) was a mistake: measurement showed **~40 ms/step, as much as
  fwd+bwd alone** at micro-batch 32. After batching it comes to 20 ms, after splitting across 8 ranks ~4.5 ms (50M model, RTX 5080).
- Correctness: `tests/check_muon.py` shows that the split version differs from plain Muon by less than bf16 alone differs from fp32
  (1.9% vs 2.4%; with NS in fp32 the difference is 0.13%). Weights on all ranks are bit-for-bit identical.
- **bf16 all-reduce** (`--grad-comm bf16`, default): the 3090 Ti cards have no P2P, so gradients go over PCIe/host.
  bf16 cuts traffic from ~252 MB to ~126 MB per step. If you suspect it hurts: `--grad-comm fp32`.
- **Default: model `253m` (DiT 1024×16, 240.8M + TE 12.6M), batch 2048 = 8 GPU × 64 × accumulation 4.** (128 and 256 per card: OOM on 24 GB.) Instead of raising the batch
  to 8192 (risk of exceeding the critical batch) we invest in a larger model. Communication per sample is the same as at
  64 × 4, wider matmuls should raise MFU, and the hidden-matrix lr scales μP-style as 1/width relative to 768
  (`1e-4 × 768/1024 = 7.5e-5` at batch 256, ×2.83 → 2.12e-4). 367 GFLOP per sample.
- **Text encoder 27M (default, `--te-size 27m`): 512 × 8, 8 heads (2 KV), MLP 1408.** It grows roughly in step with
  the denoiser (12.6M → 26.7M vs 104M → 245M). The weak point of these models is prompt understanding (counting, position, verbs),
  and the encoder processes only 64 tokens, so it costs ~2% of FLOPs (375 vs 367 GFLOP per sample). Cross-attention in the DiT
  reads 512-dim vectors instead of 384 (+4.2M parameters). Export saves both configs, and the original `pipeline.py` loads them.
  Checkpoints from before this change have no `te_config` and are treated as `13m`. To resume an old run: `--te-size 13m`.
- Considered earlier: **batch 8192 = 8 GPU × 256 × accumulation 4**. First there was 2048 = 8 × 64 × 4: 2292 img/s, 45.8 TFLOPS/GPU,
  i.e. MFU ~30% relative to 153 TFLOPS (cards with unlocked fp32 accumulation). Plenty of memory was left (11 GB at mb 64), hence
  micro-batch 256. Risk: 4× fewer steps (7 744 on the full set) and lr ×5.66. That is above the typical critical batch of small DiTs,
  so `val/loss` has to be compared with the 2048 run as a function of `train/samples` (the X axis in wandb). If it comes out worse: `--batch 2048
  --micro-batch 256` (no accumulation, the same communication per sample as at 64 × 4, but a larger micro-batch).
- Earlier, measurement on `adamo-rigga` (6 cards on PCIe 3.0 x4, 2 on x8):
  at the original batch 256 (8 × 32, no accumulation) gradient exchange took ~2/3 of the step. That gave 704 img/s
  on 8 cards, i.e. 14 TFLOPS/GPU and MFU 18%, while a single card without communication gives ~360 img/s for 116M. With ×4 accumulation the all-reduce
  runs once per 256 samples per card instead of 32, so its share drops ~8×.
- When the batch changes, the recipe rescales automatically relative to the original (batch 256):
  - **steps**: `247 805 × fraction × 256 / batch`, so still ~11 epochs (at 8192: 774 at 10%, 7 744 on the full set);
  - **AdamW lr**: given "at batch 256" and multiplied by `√(batch/256)` (the √ rule for Adam, Malladi et al. 2022).
    At 2048 that is ×2.83 (hidden 2.83e-4, consistent with Surjo: 2e-4 at 1024), at 8192 ×5.66 (hidden 5.66e-4, embedding 2.8e-3).
    `--no-lr-batch-scaling` turns it off. Muon's lr is not scaled;
  - **EMA**: `0.9995^(batch/256)` per step (0.98412 at 8192), i.e. the same window in samples as in the original;
  - eval every 1/20 of the run, `latest.pt` every 1/50, snapshots every 1/10, WSM every 1/25 over the last 20%.
  `--batch 256 --micro-batch 32` restores exactly the original batch.
- **Data: instead of a "rotating pool of shards in VRAM" we mmap from disk.** The original had 96 GB of VRAM, we have 24 GB per card.
  Shards are converted to raw `.npy` (fp16) and read with `np.load(mmap_mode="r")`. The page cache is shared
  by all processes, random access spans the whole dataset, and the order is deterministic and resumable.
  Required read rate: ~4–5k img/s × 64 KB ≈ 300 MB/s of random reads, which NVMe handles easily (an HDD would not).
- EMA is kept only on rank 0 (eval and checkpoints too).

### Model size (how much DDP can handle)
Measurements without `torch.compile`, scaled to 24 GB:

| `dim × depth` | parameters (with TE) | memory | notes |
|---|---|---|---|
| 640 × 8 (`50m`) | 63M | 4.8 GB @ mb 32 | original |
| **768 × 12 (`116m`)** | **116M** | **8.3 GB @ mb 32** | **start** |
| 1024 × 16 | 253M | 11.2 GB @ mb 16 | mb 32 will fit (~17 GB) |
| 1280 × 20 | 477M | 12.7 GB @ mb 8 | mb 16 + accumulation ×2 |
| 1536 × 24 | 802M | OOM on 16 GB | needs ZeRO-1/FSDP |

DDP communication is not the limit here: traffic and compute both grow linearly with the parameter count, so their ratio does not change.
The limit is memory (~16 B/parameter plus activations).

### Optimizer: Muon by default (`--optimizer muon`), sweep result
Sweep on `50m`, 20% of the full set, batch 2048, constant lr, 400 steps (EMA `val/loss` on 4 validation shards):

| hidden-matrix optimizer | lr (at batch 256; AdamW ×2.83) | val/loss @ 400 |
|---|---|---|
| AdamW | 1e-5 / 5e-5 / **1e-4** / 1e-3 / 1e-2 | 1.298 / 1.273 / **1.245** / 1.687 / 1.764 |
| **Muon** | 5e-3 / **1e-2** / 2e-2 / 4e-2 | 1.158 / **1.147** / 1.155 / 1.209 |

- Muon at lr 1e-2 (as in the original) is 0.10 better than the best AdamW. That is more than AdamW gains across the whole
  lr range 1e-5–1e-4. With AdamW the hidden matrices barely learn: progress comes mainly from the embedding, projections and modulation,
  and a higher lr makes training diverge. The likely cause is the adaLN gates starting at zero.
- Muon is ~10–20% slower per step (Newton-Schulz split across cards + all_gather), which pays off given this gap.
- Run `p10` (116M, AdamW 2.8e-4, 3 098 steps) produced images with no structure. The cause was the optimizer, not a bug in the code:
  fine-tuning the Aurora weights with the same loop kept `val/loss` at ~0.69.
- Muon's lr is not scaled with batch (1e-2 won at 2048). WD 0.01, beta2 of the AdamW groups 0.95, as in the original.

### Earlier version: AdamW (`--optimizer adamw`)
All parameters go through AdamW. The groups stay as in the original: embedding 5e-4, in/out projections and norms 3e-4.
These values are the original's AdamW **at the same batch 256**, so they carry over unchanged. Only the
hidden-matrix group (previously Muon) is new: `--lr-hidden`, default **1e-4**, `beta2` 0.99.
The original recipe with Muon: `--optimizer muon --schedule cosine` (WD then defaults to 0.01).

**Weight decay 0.1 and constant lr (our decisions, they differ from the original and from Surjo):**
- WD 0.1 (decoupled, `torch.optim.AdamW`) on hidden matrices and in/out projections. Embedding, norms, `mod_table` and biases have no WD.
- After warmup (2% ≈ 5k steps) **lr is constant until the end** (`--schedule constant`). Cosine remains available as `--schedule cosine`.
- In PyTorch WD acts as `p ← p·(1 − lr·wd)`, so the product is what matters. The forgetting timescale is `τ = 1/(lr·wd)`:
  for hidden matrices 1/(1e-4·0.1) = **100k steps (~40% of the run)**, for in/out projections (3e-4) ~33k steps. That is a reasonable range
  according to Wang & Aitchison 2024 (AdamW as an EMA of weights). With constant lr τ is constant too, so WD acts evenly throughout training.
  Note: in an lr sweep τ changes as well. If lr had to move far from 1e-4, it is worth rescaling WD to keep τ.
- With constant lr the weights at the end are not "annealed". EMA fills that role, and we release precisely the EMA weights, so it now matters
  more (see below). Upside: training can be extended at any time without breaking the schedule, and `val/loss`
  from short sweep runs can be compared fairly, since none of them is in a decay phase.

**Where 1e-4 comes from.** As a reference point I take Surjo-Image-Preview: 108M, so a similar scale, the same dataset and latents.
Their AdamW: lr 2e-4, betas (0.9, 0.99), no WD, clip 1.0, 5k warmup steps, cosine, **batch 1024**, width 512.
1. **Batch 1024 → 256: lr × √(256/1024) = ×0.5 → 1e-4.** This is the square-root rule for Adam (Malladi et al. 2022, derived
   from SDEs). It also gives `beta2' = 1 − ¼·(1 − 0.99) ≈ 0.9975`; I keep 0.99, because the difference is small and 0.99 is proven by Surjo.
2. **Width 512 → 768:** in μP (confirmed for DiT in Zheng et al. 2025) Adam's lr for hidden matrices scales as 1/width,
   which would give ×0.67 → ~7e-5. But our model is shallower (12 vs effectively 22 layers in Surjo), which allows a higher lr,
   and it is not in μP parameterization. These effects roughly cancel out, so I stay at 1e-4.
3. **Cross-check:** DiT (Peebles & Xie) trained all sizes from S to XL with AdamW 1e-4 at batch 256.
   That is exactly our batch, so 1e-4 is a proven, safe value.
4. Warmup matches: our 2% × 247 805 = ~5k steps, the same as in Surjo.

This is a **starting point, not the optimum**. The optimal lr of small models with QK-norm is often 2–4× higher, so before the full run
we do a short sweep (step 3b in section 4). Short runs favor higher lr, so in a tie we pick the lower one.

**What we lose without Muon:** in LLMs Muon usually gives ~1.3–2× better per-sample efficiency. In exchange AdamW is ~25% faster
per step on this hardware (116M, 1 GPU: 383 vs 278 img/s; on 8 cards the all_gather cost is added), simpler and with no communication
beyond DDP. Muon (`aurora/muon.py`, split across ranks, tested) remains as an A/B option.

**EMA (to consider):** Surjo uses 0.9999 at batch 1024. Rescaled to batch 256 (Busbridge et al. 2023: `ρ' = ρ^(1/4)`)
that is ~0.99998, i.e. a very long window. Our 0.9995 (from the original) averages ~2000 steps (~0.5M samples). DiT at batch 256
uses 0.9999. `val/loss` computed on the EMA will let us compare both variants without a new training run, if we save several EMAs at once.
For now it stays at 0.9995.

### Performance: FlashAttention, TFLOPS, MFU
At startup `train.py` computes the exact FLOPs of a step (`torch.utils.flop_counter`, fwd + bwd, averaged with the MLM steps)
and shows `TFLOPS/GPU` and `MFU` in the log (relative to the bf16 peak with fp32 accumulation: 3090 Ti = 80, 4090 = 165, 5080 = 113;
`--peak-tflops` overrides it). Cost per sample: **79 GFLOP (`50m`), 160 GFLOP (`116m`)**.

Measurement on an RTX 5080 (116M, mb 32, `torch.compile`): **~62 TFLOPS/GPU, MFU ~55%**. Kernel time profile for one step:

| part | share |
|---|---|
| matmuls (cuBLAS, ~87% of peak) | ~60% |
| Triton fusions from `torch.compile` (RMSNorm, RoPE, modulation, SwiGLU) | ~17% |
| optimizer + clip + EMA | ~10–16% |
| attention (SDPA) | ~7% |

- **FlashAttention-2 is already in use.** PyTorch SDPA itself picks the built-in FA2 kernel (`pytorch_flash::flash_fwd/bwd`)
  for self-attention in the DiT (no mask, bf16, head_dim 64). Cross-attention and the text encoder have a padding mask, so they go
  through the memory-efficient (cutlass) kernel, also fused. A separate `flash-attn` package could speed up at most part of that ~7%,
  so it is not worth adding. FA3 works only on Hopper.
- Matmuls are already close to peak, and `torch.compile` fuses the rest. Only custom kernels would give clearly more, and that does not pay off
  for an expected gain of around 10–15%.
- On the 3090 Ti the matmul peak is lower (80 vs 113 TFLOPS) and memory bandwidth is similar (~1 TB/s), so MFU should come out
  similar or higher. Expected ~45–55 TFLOPS/GPU, i.e. ~300 img/s per card for 116M (before DDP communication overhead).

### Training on part of the data: 10% by default
- `--fraction` (in `prepare_data.py convert` and in `train.py`) is always a **fraction of the full dataset**, default **0.1**.
  `convert` writes a `manifest.json` with the full shard list to the data directory, and `train.py` picks the same subset from it.
  Data downloaded with `--fraction 0.1` and training with `--fraction 0.1` therefore hit the same shards, with no risk of "10% of 10%".
- 10% is **99 of ~1000 training shards + 3 validation shards: ~39 GB, ~0.57M images**. The shards are spread evenly
  across each subset, so the data proportions match the full set.
- **The number of steps** scales by default with the fraction and the batch: `247 805 × fraction × 256 / batch`. At 0.1 that is
  **~11 epochs** as in the original: 774 steps at batch 8192 (for tests on 10% `--batch 2048 --micro-batch 64` is better: 3 098 steps)
  (~6.3M samples; for 116M ~45 min on 8× 3090 Ti at ~2.5k img/s). The log shows the number of epochs at startup. Overfitting shows up
  as a rising `val/loss`, because validation runs on shards outside the training set.
- **Moving to the full set:** `convert --fraction 1` into **the same directory** (already converted shards are skipped, only
  the missing ~90% is fetched), then `tokenize`, then `train.py --fraction 1` (247 805 steps). If any selected shard is missing,
  `train.py` exits with a readable error that suggests the command.

### WSM instead of lr decay (default)
Training runs at **constant lr** (warmup → constant value until the end), and we get the effect of lr decay after the fact through
a weighted average of the last checkpoints: **WSM, Warmup-Stable-Merge** ([Tian et al. 2025](https://arxiv.org/abs/2507.17634)).
- Theorem 3.1: the average of checkpoints θ_0..θ_k with weights `c_0 = 1−w_1`, `c_j = w_j − w_{j+1}`, `c_k = w_k` gives the same result
  as scaling the steps between them by decreasing coefficients w_1..w_k. So any decay curve can be reproduced as an average.
  A simple mean ≙ linear decay.
- In the paper **1-sqrt** came out best, **mean** right behind it, and **EMA clearly worse**. The most important factor is the **window length**.
- `train.py` saves raw weights (fp32, without optimizer and EMA) to `<out>/merge/step_*.pt` every `--merge-every` steps
  (default every 4% of training) over the last 20% of training (`--merge-start 0.8`). That gives ~6 files, **~6.5 GB for 272M**
  (~1.1 GB each), regardless of run length. `--merge-every 0` turns the saves off. Previously it was every 1% over 30% (~31 files);
  reduced to save disk space. The cost is a coarser grid of windows: in `p10` the best was a 5% window with 6 checkpoints.
- `merge.py <run>` averages them for every combination of scheme (`1-sqrt`, `mean`, `cosine`) and window (4/8/12/20% of training, i.e. 2/3/4/6 checkpoints),
  computes `val/loss` on the hold-out, prints a comparison with the raw weights and with EMA, and saves the best variant to `<run>/merged.pt`.
  Then `export.py <run>/merged.pt ...` as usual. So the window and scheme are chosen on data, not up front.
- With constant lr you can merge at any moment (e.g. from the last 10% of training so far) to see how good the model
  is now, without interrupting training. Training can also be extended: nothing has been decayed.
- We still compute EMA (0.9995), because it is cheap and gives `val/loss` in the log during training. At the end `merge.py` shows whether
  WSM beats it.

### Checkpoints
- Eval (`val/loss` on EMA) every `--eval-every` steps, default **every 1/20 of the run**.
- `<out>/latest.pt` every `--ckpt-every` steps (default **every 1/50 of the run**, on the full set at batch 8192 every 154 steps).
  Full state (weights, optimizer, EMA, step), **overwritten** atomically, used for resuming: the same `torchrun` with the same `--out`.
  Size ~2.3 GB for 116M.
- `<out>/snap_<step>.pt` every `--keep-every` steps (default **every 1/10 of the run**),
  weights + EMA only (~1 GB for 116M), **not overwritten**. Each one can be exported:
  `python export.py runs/x/snap_0001545.pt exports/x_half`.
  `--keep-every 0` turns snapshots off.
- `<out>/merge/step_<step>.pt`: raw weights for WSM, described above.
- Rank 0 saves everything. A save always happens at the end of training.

### wandb
- Turns on automatically when wandb is logged in (`WANDB_API_KEY` or an entry in `~/.netrc` after `wandb login`).
  Without a login training continues with the message "wandb: off". The project defaults to `trenowanie_generatora_obrazkow`
  (`--wandb <project>`), `--no-wandb` turns it off.
- Run name = name of the `--out` directory. The run ID is in `<out>/wandb_id.txt`, so resumed training appends to the
  same run in wandb.
- Every `--log-every` steps: `train/loss_fm`, `train/loss_mlm`, `train/grad_norm`, `lr_mult`, `steps_per_s`, `imgs_per_s`,
  `tflops_per_gpu`, `mfu`. Every `--eval-every`: `val/loss` (EMA) and `val/loss` in 4 t buckets. Config = all arguments.

## 3. Estimates

- **Disk** (training machine): ~370 GB for the converted data + ~10 GB of captions. `convert --download --delete-raw`
  downloads and converts shard by shard, so the raw `.npz` files are never all on disk at once. This computer (73 GB free) is not suitable.
- **RAM**: the more the better for the page cache, but it is not required. Workers do not load data into RAM, everything goes through mmap.
- **VRAM** (measured on 3090 Ti, 116M): ~10 GB at mb 32, ~11 GB at mb 64. Mb 256 estimated at ~17–18 GB, to be checked at startup.
- **Time (116M, AdamW)**: an RTX 5080 gives ~383 img/s per card at mb 32; the 3090 Ti has similar bf16 throughput with fp32 accumulation.
  At ~80% scaling that comes to ~2.5k img/s on 8 cards, i.e. **~6–7 h** for 63.4M samples (247 805 steps × 256).
  With Muon ~25% longer. For `50m` ~3.5–5 h. The first 1000 steps will show the real number (log `img/s`, `eta`).

## 4. Steps

```bash
# osobny venv, szczegóły w README
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install -r requirements.txt
# referencyjny model: tokenizer, dekoder FLUX.2, pipeline.py, wagi do porównania
huggingface-cli download AuroraAI-Research/AuroraIMG2-50M-Preview --local-dir AuroraIMG2-50M-Preview

# 0. sprawdzić format captionów w prawdziwym shardzie (parser jest odporny na listy/dict/JSON, ale trzeba to zobaczyć)
python prepare_data.py convert --out data/aurora --download --limit 1
python prepare_data.py inspect data/aurora/_raw/data/<shard>.npz   # (albo pobrać ręcznie 1 shard bez --delete-raw)

# 1. dane: domyślnie 10% (~39 GB); później `--fraction 1` do tego samego katalogu dociąga resztę (~385 GB razem)
python prepare_data.py convert  --out data/aurora --download --delete-raw --workers 6
python prepare_data.py tokenize --data data/aurora --tokenizer AuroraIMG2-50M-Preview/tokenizer/tokenizer.json

# 2. punkt odniesienia: val loss opublikowanych wag na naszym hold-oucie (to jest liczba do pobicia)
python train.py --data data/aurora --out runs/ref --eval-only --load-hf AuroraIMG2-50M-Preview

# 3. krótki run kontrolny na 8 GPU (~300 kroków przy batchu 2048): sprawdzić img/s, czy loss spada, czy nie ma NaN
torchrun --nproc_per_node 8 train.py --data data/aurora --out runs/try --size 116m --steps 300 --eval-every 100

# 3b. sweep lr dla macierzy ukrytych (wartości przy batchu 256, skalowane x2.83): ~600 kroków każdy, najniższy EMA val/loss
for lr in 5e-5 1e-4 2e-4 4e-4; do
  torchrun --nproc_per_node 8 train.py --data data/aurora --out runs/lr_$lr --size 116m --steps 600 \
    --eval-every 100 --lr-hidden $lr --merge-every 0 --keep-every 0
done
# 3c. (opcjonalnie) A/B z Muonem; porównać val/loss względem czasu zegarowego, nie kroków
torchrun --nproc_per_node 8 train.py --data data/aurora --out runs/ab_muon --size 116m --optimizer muon

# 4. trening na 10% danych (domyślnie: batch 2048, 3 098 kroków, ~11 epok; wznawia się sam z runs/p10/latest.pt)
torchrun --nproc_per_node 8 train.py --data data/aurora --out runs/p10 --size 116m --lr-hidden <z 3b>

# 4b. jeśli pomysł działa: całość (najpierw convert --fraction 1 + tokenize), 247 805 kroków
torchrun --nproc_per_node 8 train.py --data data/aurora --out runs/aurora --size 116m --lr-hidden <z 3b> --fraction 1

# 5. WSM: uśrednienie checkpointów z końcówki (wybór schematu i okna na val), eksport do formatu HF + siatka 8 promptów
python merge.py runs/p10                       # -> runs/p10/merged.pt, tabela val/loss: surowe / EMA / WSM
python export.py runs/p10/merged.pt exports/p10   # (albo runs/p10/latest.pt dla EMA)
python sample.py exports/p10 --out grid.png
python sample.py AuroraIMG2-50M-Preview --out grid_ref.png
```

First, `torchrun --nproc_per_node 8 tests/check_nccl.py`: a test of communication alone, with bandwidth and an estimate of the all-reduce cost
per step. On `adamo-rigga` (modded driver with P2P) you need **`NCCL_P2P_LEVEL=SYS`**. Without it NCCL does not use P2P between cards
under different root ports, tries `/dev/shm` and fails with `Error while attaching to shared memory segment`. Details in [docs/performance.md](docs/performance.md)
(section "NCCL on GeForce cards"). With P2P, communication is faster than I assumed in the estimates (which assumed PCIe via the host),
so the DDP overhead and Muon's all_gather should be smaller.

## 5. Success criteria
1. EMA `val/loss` at the end ≤ the value from step 2 (published 50M weights). The 116M model should beat it. This is the main, cheap metric.
   The breakdown into `t` buckets shows where we might be falling behind.
2. 8-prompt grid visually comparable with `samples/grid.png`.
3. (optional) GenEval 2: ~6.0 GM / ~36 AM at 50 Euler steps, CFG 3.0.

## 6. Files
| file | what it does |
|---|---|
| `aurora/model.py` | text encoder + DiT, weight names 1:1 with HF, `SIZES` presets (`50m`, `116m`) |
| `aurora/muon.py` | Muon: batching by shape + split across ranks + all_gather |
| `aurora/data.py` | mmap store, deterministic and resumable stream, hold-out |
| `prepare_data.py` | `inspect` / `convert` (download + conversion) / `tokenize` |
| `train.py` | DDP training, Muon+AdamW, EMA, MLM, eval, checkpoints, wandb |
| `merge.py` | WSM: weighted averaging of checkpoints from `merge/`, scheme and window chosen on validation |
| `export.py` | checkpoint → directory in HF format (works with the original `pipeline.py`) |
| `sample.py` | prompt grid from the README (requires diffusers with `AutoencoderKLFlux2`) |
| `tests/check_model.py` | agreement with the published weights and the reference code |
| `tests/check_muon.py` | split Muon == plain Muon, weights identical across ranks (1 process and `torchrun` 2×) |

## 7. Test status (local, 1× RTX 5080)
- ✅ architecture: strict load + output identical to the reference, 12.59M + 50.43M parameters
- ✅ data pipeline on synthetic shards in the dataset format (list/dict captions, images without captions)
- ✅ 1-GPU training with `torch.compile` + accumulation, resuming from a checkpoint
- ✅ DDP path (2 processes, gloo, bf16 hook, `no_sync`)
- ✅ export → eval-only gives the same val loss as the EMA in training
- ✅ split Muon: matches plain Muon within bf16 noise, identical weights on 2 ranks
- ✅ `--size 116m`: 1-GPU training (Muon and AdamW), DDP with 2 ranks and split Muon, resuming, export with the 768×12 config
- ✅ clean venv (uv, torch 2.11.0+cu128, diffusers 0.42.1): tests, training, export, `sample.py` on the published weights
  (grid matches the model card) and on the exported 116M
- ⏳ not tested: real shards, NCCL on 8 cards

## Sources
- Surjo-Image-Preview, model card (AdamW recipe, batch 1024, lr 2e-4)
- [Malladi et al. 2022, On the SDEs and Scaling Rules for Adaptive Gradient Algorithms](https://arxiv.org/abs/2205.10287): the √ rule for Adam
- [Zheng et al. 2025, Scaling Diffusion Transformers Efficiently via μP](https://arxiv.org/abs/2505.15270v2): μP for DiT/PixArt/MMDiT
- [Busbridge et al. 2023, How to Scale Your EMA](https://arxiv.org/pdf/2307.13813): scaling EMA with batch
- Peebles & Xie 2023, DiT: AdamW 1e-4, batch 256, EMA 0.9999
