# Hydra TTE: smoke-test and performance patch

This archive contains the performance/correctness patch for the unified Hydra runner.

## Fast end-to-end check

Check all configured experiments on Abakan without running full epochs:

```bash
python train.py -m "experiment=glob(*)" city=abakan device=cuda smoke_test=true
```

Check the newly integrated DeepI2T/DeepIST variants:

```bash
python train.py -m experiment=deepi2t,deepi2t_vec,deepist_vec city=abakan device=cuda smoke_test=true
```

The default smoke test performs 10 train batches and 3 validation batches per model, disables checkpoint writes and skips prediction plots. You can make it even smaller:

```bash
python train.py -m experiment=deepi2t,deepi2t_vec,deepist_vec city=abakan device=cuda \
  smoke_test=true smoke.train_batches=3 smoke.val_batches=1
```

A normal full run is unchanged by batch limits because `max_train_batches` and `max_val_batches` are `null` by default:

```bash
python train.py experiment=deepi2t_vec city=abakan device=cuda
```

## Important fixes

- `DeepIST-Vec` now honors `trainer.epochs`. Its repository-style `num_iter` is an upper bound; effective iterations are capped at `epochs * train_batches_per_epoch`.
- Every trainer supports `max_train_batches` / `max_val_batches`, which is what makes a real cross-model smoke test possible.
- `DeepI2T-Vec` uses DataLoader workers, pinned memory, persistent workers, prefetching and AMP by default.
- `DeepI2T-Vec` caches the CRS transformer, rendered grid tensors and decoded MVT tiles. SQLite is opened immutable/read-only.
- DeepI2T validation no longer calls `.item()` for every sample on CUDA.
- `DeepIST` normal input no longer silently zeroes the speed channel.
- Raster DeepIST keeps images as `uint8` on CPU/DataLoader and normalizes after transfer; it also has a per-worker image LRU cache and AMP.
- cuDNN autotuning is enabled by default (`deterministic: false`). Set `deterministic=true` for stricter reproducibility.
- Raster `DeepI2T` is now integrated as `experiment=deepi2t` and reads datasets built by `deepi2t_abakan.zip`.
- Raster DeepI2T uses per-worker PNG LRU caching, pinned memory, persistent workers, chunked GPU image encoding and AMP.
- DeepI2T Optuna batch sizes were reduced to avoid excessive transient layout RAM.

## DeepI2T vector map integrity

`allow_missing_tiles` is now `false` by default. This intentionally fails when MBTiles do not cover a requested grid instead of silently training on blank map tensors.

If edge gaps are expected and you explicitly want the old permissive behavior:

```bash
python train.py experiment=deepi2t_vec city=abakan \
  dataset.vector_map.allow_missing_tiles=true
```

## RAM tuning for DeepI2T-Vec

Default values:

```yaml
trainer:
  num_workers: 4

dataset:
  vector_map:
    ram_cache_grids: 256
    ram_cache_tiles: 64
```

If host RAM is tight, reduce workers/caches, for example:

```bash
python train.py experiment=deepi2t_vec city=abakan device=cuda \
  trainer.num_workers=2 \
  dataset.vector_map.ram_cache_grids=128 \
  dataset.vector_map.ram_cache_tiles=32
```

## Recommended sequence

1. Run `smoke_test=true` for the two new models.
2. Run `smoke_test=true` for `experiment=glob(*)`.
3. Run one real epoch of one model if desired (`trainer.epochs=1`, without `smoke_test`).
4. Only after that start Optuna/full training.

## Raster DeepI2T

The default dataset path follows the supplied builder layout:

```text
/home/jupyter/deepi2t/deepi2t_<city>/build/<city>_deepi2t
```

For Abakan:

```bash
python train.py experiment=deepi2t city=abakan device=cuda smoke_test=true
```

If the builder output is elsewhere, override it directly:

```bash
python train.py experiment=deepi2t city=abakan device=cuda \
  dataset.data_dir=/your/path/abakan_deepi2t
```

## Dataset-specific safety defaults

- `deepist`: `dataset.disable_speed_channel=true` by default to avoid target leakage from the speed channel.
- `deepi2t_vec`: `dataset.vector_map.allow_missing_tiles=true`; rare uncovered MVT areas are rendered as background and the worker emits a warning on the first missing tile.

## 2026-08-09 DeepIST AMP fix

Raster DeepIST now allocates its temporal sequence buffer with the CNN embedding dtype.
This fixes AMP/autocast runs where CNN embeddings are float16/bfloat16 while the input
image tensor was promoted to float32. Smoke-limited runs now print an explicit
`SMOKE TEST PASSED: <model>` marker after successful completion.

## Inode-safe raster DeepIST HDF5

Raster DeepIST now prefers `/home/jupyter/deepist/<city>/deepist_dataset_raster_hdf5`
containing `train.h5`, `val.h5`, and `test.h5`. `dataset.storage=auto` also keeps the
old PNG layout readable for compatibility. New HDF5 builds store only R(path) and B(map)
channels; G(speed) is reconstructed as zeros and never stored.
