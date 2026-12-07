# neurons

3D electron-microscopy neuron instance segmentation. A VoxelDiT2-3D diffusion transformer is
pretrained self-supervised (`cpt_alldata`) and then fine-tuned jointly for image reconstruction and
instance affinities (`sft_alldata`); instances come from a Mutex Watershed on the predicted affinities.

## Setup

```bash
pip install -r requirements.txt        # `sudo ./setup.sh` builds a fresh Ubuntu GPU box (conda + CUDA)
```

Data goes in `data/{SNEMI3D,CREMI3D,MICRONS}` (or set `NEURONS_DATA_DIR`); see `docs/DATASETS.md`.
`samples/` holds three tiny crops for tests and demos.

## Train

```bash
python scripts/train.py --config-name cpt_alldata                      # self-supervised
python scripts/train.py --config-name sft_alldata ckpt_path=<cpt_run>/checkpoints/final_model.ckpt
python scripts/train.py --config-name cpt_alldata training.devices=1 training.fast_dev_run=true   # smoke test
```

Both configs share one architecture, so the cpt checkpoint warm-starts sft. Runs are written to the
Hydra run directory; resume with `training.resume_from_checkpoint=<run_dir>/checkpoints/last.ckpt`.

## Layout

| Path | Contents |
|---|---|
| `neurons/models`, `modules`, `losses` | VoxelDiT2-3D network, Lightning modules, losses |
| `neurons/datasets`, `datamodules`, `transforms` | lazy HDF5 volumes, joint cpt/sft datamodule |
| `neurons/inference`, `metrics` | Mutex Watershed, instance metrics (ARI, AMI, VOI, TED) |
| `neurons/viz` | USD / Isaac Sim / Warp renderers |
| `scripts/` | `train.py`, `make_samples.py`, `selftest.py` |
| `docs/` | `DATASETS.md`, `TERMINOLOGY.md` |

## Tests

```bash
pytest tests
```

`tests/test_emray.py` and `test_stage.py` import `warp-lang`, `usd-core`, `zmesh` and `kimimaro` (all in
`requirements.txt`) and error at collection without them.
