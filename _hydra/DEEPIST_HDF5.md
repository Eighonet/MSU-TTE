# Raster DeepIST: inode-safe HDF5 dataset

New raster DeepIST datasets should be generated with:

```bash
python builders/build_deepist_raster_hdf5_unified.py \
  --trips /path/to/<city>.zip \
  --raster-mbtiles /path/to/<city>.mbtiles \
  --out-dir /home/jupyter/deepist/<city>/deepist_dataset_raster_hdf5 \
  --workers 4
```

The trip CSV (directly or inside the ZIP) must use the same schema as Abakan:
`Id, Coordinates, OSMids, Timestamps, Total_time`.

The result contains only a few filesystem entries:

```text
deepist_dataset_raster_hdf5/
  train.h5
  val.h5
  test.h5
  metadata.json
  splits.csv
  failed.csv
```

Each HDF5 split stores flat `uint8` frames plus `sample_offsets` for random access by trip.
Only two image channels are physically stored: R=path geometry and B=raster map context.
The old G/speed channel is intentionally absent because it previously leaked target-related
information; the Hydra loader reconstructs it as zeros.

Default compression is `gzip` level 1. For faster building at somewhat larger disk size use:

```bash
--h5-compression lzf
```

For maximum speed / no compression use `--h5-compression none`.

Hydra usage is unchanged:

```bash
python train.py experiment=deepist city=omsk device=cuda smoke_test=true
```

`conf/dataset/deepist.yaml` defaults to the new HDF5 directory and `storage: auto`.
If an old PNG dataset is still needed, override `dataset.data_dir`; the legacy layout remains
supported automatically.
