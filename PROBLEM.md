# PROBLEM: trening od zera zatrzymuje się na val/loss ~1,09, a opublikowany AuroraIMG2-50M osiąga 0,693

[English](PROBLEM_en.md)

## Status: NAPRAWIONE w kodzie (2026-10-30), wymaga ponownego treningu

`aurora/model.py` używa teraz poprawnego adaLN-Zero: bramki (`ada`, `mod_table`) zerowe, projekcje wyjściowe za bramkami
(`attn.out`, `mlp.out_proj`) z normalną inicjalizacją. `tests/check_grads.py` sprawdza, czy każdy parametr dostaje
niezerowy gradient po kilku krokach. Na poprawionym kodzie test przechodzi, na starym nie. Stary kod wykazywał też
martwe `time_mlp.*` i `ada.*`: embedding kroku czasowego trafia do sieci wyłącznie przez bramki, więc **stary model w
ogóle nie dostawał poziomu szumu t**. Test opublikowanych wag (`tests/check_model.py`) nadal przechodzi (forward bez
zmian). Wszystkie runy wymienione niżej trzeba powtórzyć.

## W skrócie: przyczyna

**W każdym bloku denoisera self-attention i MLP są martwe od kroku 0 i nigdy się nie trenują.**
`Denoiser.init_weights()` w `aurora/model.py` zeruje oba czynniki:
- bramki adaLN: `ada.weight`, `ada.bias` i `mod_table` są zerowe, więc `gate1 = gate2 = 0`;
- projekcje wyjściowe za tymi bramkami: `attn.out.weight` i `mlp.out_proj.weight` są zerowe.

Blok liczy `x + gate * out(...)`. Gradient względem `gate` jest proporcjonalny do `out(...)`, czyli 0. Gradient względem
`out.weight` jest proporcjonalny do `gate`, czyli też 0. Oba zostają dokładnie zerowe na zawsze. Muon zamienia zerowy
gradient na zerową aktualizację, a AdamW zostawia zera zerami. Shift i scale zasilają tylko martwą gałąź, więc też nie
dostają gradientu.

Uczą się tylko `cross.out` (bez bramki, zerowa inicjalizacja, ale niezerowe wejście) oraz `patch_in`/`patch_out`.
Wytrenowany model to stos warstw cross-attention bez mieszania przestrzennego i bez MLP. To wyjaśnia:
- ten sam próg (~1,05–1,10) dla 50M / 116M / 253M, AdamW / Muon, batcha od 256 do 8192, DDP / DiLoCo, od 2 tys. do
  247 tys. kroków;
- nietypowo silne poleganie na tekście: `text_gain` 0,155 u nas wobec 0,010 u Aurory;
- to, że fine-tuning opublikowanych wag Aurory naszą pętlą działał poprawnie (`val/loss` zostawała ~0,69), bo jej wagi
  nie są zerowe.

Sprawdzone 50-krokowym runem lokalnym (50m, Muon + AdamW): po treningu blok 3 nadal ma max |w| = 0,0 dla
`attn.out.weight`, `mlp.out_proj.weight`, wierszy bramek w `mod_table` i `ada.weight`. Ruszył się tylko
`cross.out.weight` (8,6e-3).

**Proponowana poprawka:** zerować tylko jeden czynnik każdego iloczynu. Standardowe adaLN-Zero z DiT / PixArt zeruje
modulację (`ada`, `mod_table`) i zostawia normalną inicjalizację `attn.out` / `mlp.out_proj`, albo odwrotnie. Potem
ponownie uruchomić `tests/check_model.py` i dodać test sprawdzający, że każdy parametr dostaje niezerowy gradient po
jednym kroku. Text encodera to nie dotyczy (jego gałęzie rezydualne nie mają bramek, więc zerowo inicjalizowane warstwy
`out` dostają gradienty).

## Cel

Odtworzyć https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview (text encoder 12,6M + DiT 50,4M, rectified
flow na latentach FLUX.2, 256×256) na 8× RTX 3090 Ti (`adamo-rigga`: 6 kart na PCIe 3.0 x4, 2 na x8, zmodyfikowany
sterownik z P2P, uruchamiane z `NCCL_P2P_LEVEL=SYS`; odblokowana akumulacja w fp32, więc szczyt bf16 to 153 TFLOPS).
Potem skalować w górę (presety 116m / 253m).

## Co jest sprawdzone i poprawne

- **Forward / architektura:** opublikowane wagi ładują się w trybie strict do `aurora/model.py` i dają wyniki identyczne
  bit w bit z referencyjnym `pipeline.py` (`tests/check_model.py`).
- **Konwencja straty:** `z_t = (1-t)·x0 + t·eps`, cel `eps − x0`, t ~ logit-normal. Opublikowany model ma w naszej
  ewaluacji 0,693, więc był trenowany w tej samej konwencji.
- **Dane / tokenizacja / captiony:** prawdziwe opisowe captiony (~2,7 na obraz). Opublikowany model osiąga 0,693 przez
  nasz loader. Ewaluacja per shard nie pokazuje przecieku między treningiem a walidacją: Aurora ma tę samą stratę na
  shardach treningowych i walidacyjnych.
- **Pętla treningowa:** fine-tuning od opublikowanych wag z `train.py` utrzymuje `val/loss` ~0,69.

## Historia eksperymentów (val = EMA `val/loss` na 4 odłożonych shardach, 4096 próbek; Aurora = 0,693)

| run | ustawienia | wynik |
|---|---|---|
| p10 | 116m, AdamW 2.8e-4, batch 2048, 10% danych, 3 098 kroków | 1,119 (stara walidacja na 3 shardach), próbki jak szum |
| full_253m | 253m + TE 27m, Muon, batch 2048 | 1,079 przy 3,2 mln próbek |
| full_253m_b8192 | to samo, batch 8192 | 1,063 przy 15,9 mln próbek, płasko |
| lr sweep 50m | AdamW 1e-5…1e-2, 400 kroków @ 2048 | najlepsze 1,245 (1e-4); ≥1e-3 rozbiega się |
| Muon sweep 50m | 5e-3 / 1e-2 / 2e-2 / 4e-2 | 1,158 / **1,147** / 1,155 / 1,209 |
| aurora50m_b256 | dokładny przepis, DDP, batch 256 | 1,152 na kroku 2000 (zatrzymane, 929 img/s) |
| MuLoCo H=100 | DiLoCo, Muon 1e-2, outer 0.7/0.9 | ~1,14, potem pogorszenie |
| warianty MuLoCo | od checkpointu z kroku 10000 | najlepsze H=16, zwykłe uśrednianie, Muon 3.5e-3: 1,135 @ 12k |
| **muloco50m_final** | 50m, H=16, uśrednianie, Muon 3.5e-3, 247 805 kroków (= budżet Aurory) | **1,111 @ 12,4k → 1,0876 @ 247,8k** |

Wszystkie te runy mają tę samą inicjalizację z martwymi gałęziami, więc żadnym wnioskom o optymalizatorze ani batchu
nie można ufać dla działającego modelu. W szczególności porównanie Muon kontra AdamW, rozumowanie o krytycznym batchu
i ustawienia MuLoCo trzeba sprawdzić ponownie po poprawce.

## Infrastruktura, która działa i warto ją zachować

- `train.py`: DDP albo `--diloco H` (MuLoCo: lokalny Muon bez shardowania, uśrednianie co H kroków, synchronizacja w
  bf16, `--outer-lr/--outer-momentum`), stały lr + WSM (`merge.py`), EMA, wandb (automatycznie po zalogowaniu, jeden
  run na `--out`), logowanie TFLOPS/MFU, `--eval-only` z `text_gain` i `--per-shard`; wznowienie zachowuje
  hiperparametry z linii poleceń (nie z checkpointu).
- Przepustowość (50m, 8× 3090 Ti): DDP batch 256 ~930 img/s (ograniczone przez PCIe); MuLoCo H=16 ~3,6 tys. img/s.
- Dane: `prepare_data.py convert/tokenize`, `--fraction` (domyślnie 0,1), `data/aurora_full` zawiera pełny zbiór.

## Inne znane problemy / do zrobienia
- Przy wznowieniu z innymi ustawieniami zewnętrznego optymalizatora używany jest bufor momentum z checkpointu
  (nieaktualny). Powinien być zerowany przy zmianie hiperparametrów zewnętrznych.
- Opcja `--grad-comm powersgd` nie była testowana na NCCL (lokalny test na gloo się zawiesił).
- Szczegóły inicjalizacji poza bramkami (wartości std, text encoder) były zgadywane. README ich nie podaje.
