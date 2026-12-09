#!/usr/bin/env python
"""Copy the teaching crops out of the source data tree into ./em_samples (numpy + h5py only, CPU, deterministic).

    python scripts/make_samples.py --data-root DIR  (or $NEURONS_SOURCE_DATA_ROOT) [--out ./em_samples] [--only snemi3d cremi3d microns]

The data tree is opened read-only. One HDF5 per sample, axis order (z, y, x):
  /raw                    uint8, gzip 4            EM intensity, source values untouched
  /instance               uint8 | uint16 | uint32  compact ids 0..K, 0 = background, 1 = the LARGEST instance (absent if image-only)
  /instance_original_ids  uint64 (K+1,)            original id of compact id i
  /instance_voxel_counts  uint32 (K+1,)            voxels per compact id (entry 0 = background)
  /instance_bbox_zyx      int32 (K+1, 6)           z0, y0, x0, z1, y1, x1, upper bounds exclusive (row 0 unused)
  root attributes         voxel_size_zyx_nm, axis_order, source_*, intensity_norm_*, label_convention, citation, licence, ...
"""
import argparse, hashlib, json, os
import h5py
import numpy as np

CROPS = json.loads(r"""[
 {
  "name": "snemi3d",
  "role": "core",
  "raw": "SNEMI3D/AC3_em_inputs.h5",
  "seg": "SNEMI3D/AC3_labels.h5",
  "offset_zyx": [
   0,
   320,
   416
  ],
  "shape_zyx": [
   100,
   512,
   512
  ],
  "voxel_size_zyx_nm": [
   30.0,
   6.0,
   6.0
  ],
  "label_convention": "gapped",
  "skeleton_subject_ids": [
   10,
   2,
   5
  ],
  "expected_n_instances": 138,
  "expected_bytes": 25276617,
  "dataset_name": "SNEMI3D, stack AC3 (the challenge test stack; image identical to test_em_inputs.h5)",
  "species": "mouse (Mus musculus)",
  "tissue": "somatosensory cortex (S1)",
  "imaging_modality": "ssSEM (ATUM tape collection + SEM)",
  "citation": "Kasthuri, N. et al. (2015), Saturated Reconstruction of a Volume of Neocortex, Cell 162(3):648-661.",
  "licence": "not stated in the local docs (source-project doc/DATASETS.md, scripts/download_*.py)",
  "notes": "AC3_labels.h5 is not produced by any source-project script and its provenance is undocumented locally; it is aligned with the image (membranes are darker under label 0). Section brightness flickers strongly (per-section mean 110..207): normalise per section before volume rendering."
 },
 {
  "name": "cremi3d",
  "role": "core",
  "raw": "CREMI3D/cremi3d_sample_A_volume.h5",
  "seg": "CREMI3D/cremi3d_sample_A_segmentation.h5",
  "offset_zyx": [
   45,
   120,
   120
  ],
  "shape_zyx": [
   75,
   768,
   768
  ],
  "voxel_size_zyx_nm": [
   40.0,
   4.0,
   4.0
  ],
  "label_convention": "filled",
  "skeleton_subject_ids": [
   30,
   5,
   2
  ],
  "expected_n_instances": 9017,
  "expected_bytes": 37380680,
  "dataset_name": "CREMI challenge (MICCAI 2016), sample A",
  "species": "fruit fly (Drosophila melanogaster), adult",
  "tissue": "brain",
  "imaging_modality": "ssTEM",
  "citation": "Funke, Saalfeld, Bock, Turaga, Perlman - CREMI Challenge, https://cremi.org/ ; FAFB: Zheng et al. 2018, Cell.",
  "licence": "not stated in the local docs (source-project doc/DATASETS.md, scripts/download_*.py)",
  "notes": "Ids tile space (no zeros). Thousands of ids are specks of a few voxels: ids are size-ordered, so keep ids <= N for the large neurites. Almost every neurite runs across the sections (along z)."
 },
 {
  "name": "microns",
  "role": "extra",
  "raw": "MICRONS/minnie65_mip0_4096x4096x800_x80000_y70000_z16500_volume.h5",
  "seg": "MICRONS/minnie65_mip0_4096x4096x800_x80000_y70000_z16500_v1300_segmentation.h5",
  "offset_zyx": [
   650,
   300,
   1000
  ],
  "shape_zyx": [
   75,
   384,
   384
  ],
  "voxel_size_zyx_nm": [
   40.0,
   8.0,
   8.0
  ],
  "label_convention": "filled",
  "skeleton_subject_ids": [
   31,
   12,
   4
  ],
  "expected_n_instances": 278,
  "expected_bytes": 7835703,
  "dataset_name": "MICrONS minnie65, EM mip 0, segmentation v1300",
  "species": "mouse (Mus musculus)",
  "tissue": "visual cortex (V1)",
  "imaging_modality": "ssTEM",
  "citation": "MICrONS Consortium (2025), Functional connectomics spanning multiple areas of mouse visual cortex, Nature (preprint bioRxiv 2021.07.28.454025).",
  "licence": "not stated in the local docs (source-project doc/DATASETS.md, scripts/download_*.py)",
  "notes": "Original ids are 18-digit uint64 root ids: keep them as integers or strings, never as float or JSON numbers. Low native contrast: display with the intensity_norm window. The source files carry no HDF5 attributes; the voxel size comes from the docs."
 }
]""")


def compact_by_size(lab):
    """0 stays background; compact id 1 is the largest instance (ties: smaller original id first)."""
    uniq, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    inv = inv.reshape(lab.shape)
    fg = np.flatnonzero(uniq != 0)
    order = fg[np.lexsort((uniq[fg], -cnt[fg]))]
    lut = np.zeros(uniq.size, dtype=np.uint32)
    lut[order] = np.arange(1, order.size + 1, dtype=np.uint32)
    k = order.size
    dtype = np.uint8 if k <= 0xFF else np.uint16 if k <= 0xFFFF else np.uint32
    orig = np.zeros(k + 1, dtype=np.uint64)
    orig[1:] = uniq[order].astype(np.uint64)
    counts = np.zeros(k + 1, dtype=np.uint32)
    counts[1:] = cnt[order]
    counts[0] = lab.size - int(cnt[order].sum())
    return lut[inv].astype(dtype), orig, counts


def bboxes(compact, k):
    """(K+1, 6) int32: z0, y0, x0, z1, y1, x1 (exclusive upper bounds); row 0 (background) is all zeros."""
    out = np.zeros((k + 1, 6), dtype=np.int32)
    flat = compact.ravel()
    for ax in range(3):
        shape = [1, 1, 1]
        shape[ax] = compact.shape[ax]
        coord = np.broadcast_to(np.arange(compact.shape[ax], dtype=np.int32).reshape(shape), compact.shape).ravel()
        lo = np.full(k + 1, compact.shape[ax], dtype=np.int32)
        hi = np.full(k + 1, -1, dtype=np.int32)
        np.minimum.at(lo, flat, coord)
        np.maximum.at(hi, flat, coord)
        out[:, ax], out[:, ax + 3] = lo, hi + 1
    out[0] = 0
    return out


def write_sample(c, data_root, out_dir):
    voxel = np.asarray(c["voxel_size_zyx_nm"], dtype=np.float64)
    sl = tuple(slice(o, o + s) for o, s in zip(c["offset_zyx"], c["shape_zyx"]))
    raw_path = os.path.join(data_root, c["raw"])
    with h5py.File(raw_path, "r") as f:               # read-only
        full_shape = f["main"].shape
        raw = f["main"][sl]
    assert raw.dtype == np.uint8
    sidecar = raw_path + ".norm.json"
    norm = json.load(open(sidecar)) if os.path.exists(sidecar) else None
    compact = None
    if c["seg"]:
        with h5py.File(os.path.join(data_root, c["seg"]), "r") as f:
            lab = f["main"][sl]
        compact, orig, counts = compact_by_size(lab)
        assert (orig[compact] == lab.astype(np.uint64)).all(), "ids must stay traceable"
        assert orig.size - 1 == c["expected_n_instances"], (c["name"], orig.size - 1)
    chunks = tuple(min(a, b) for a, b in zip((16, 128, 128) if voxel[0] / voxel[2] >= 2 else (64, 64, 64), raw.shape))
    kw = dict(compression="gzip", compression_opts=4, shuffle=False, track_times=False)
    path = os.path.join(out_dir, c["name"] + ".h5")
    with h5py.File(path, "w") as f:
        for name, arr in (("raw", raw), ("instance", compact)):
            if arr is None:
                continue
            d = f.create_dataset(name, data=arr, chunks=chunks, **kw)
            d.attrs["voxel_size_zyx_nm"] = voxel
            d.attrs["resolution_zyx_nm"] = voxel
            d.attrs["axis_order"] = "zyx"
        if compact is not None:
            f.create_dataset("instance_original_ids", data=orig, track_times=False)
            f.create_dataset("instance_voxel_counts", data=counts, track_times=False)
            f.create_dataset("instance_bbox_zyx", data=bboxes(compact, orig.size - 1), track_times=False)
        a = f.attrs
        a["layout_version"] = 1
        a["sample"] = c["name"]
        a["dataset_name"] = c["dataset_name"]
        a["voxel_size_zyx_nm"] = voxel
        a["axis_order"] = "zyx"
        a["physical_extent_zyx_nm"] = voxel * np.asarray(raw.shape)
        a["source_path"] = raw_path
        a["source_dataset"] = "main"
        a["source_label_path"] = os.path.join(data_root, c["seg"]) if c["seg"] else ""
        a["source_label_dataset"] = "main" if c["seg"] else ""
        a["source_offset_zyx"] = np.asarray(c["offset_zyx"], dtype=np.int64)
        a["source_shape_zyx"] = np.asarray(c["shape_zyx"], dtype=np.int64)
        a["source_full_shape_zyx"] = np.asarray(full_shape, dtype=np.int64)
        p01, p99 = np.percentile(raw, [1, 99])
        # load_sample needs a finite window with hi > lo
        lo, hi = (float(norm["min"]), float(norm["max"])) if norm else (float(p01), float(p99))
        if not hi > lo:
            lo, hi = 0.0, 255.0
        a["intensity_norm_min"], a["intensity_norm_max"] = lo, hi
        a["intensity_norm_source"] = os.path.basename(sidecar) if norm else "p01/p99 of the crop (no sidecar next to the source file)"
        a["intensity_p01"], a["intensity_p99"] = float(p01), float(p99)
        a["label_convention"] = c["label_convention"]
        a["instance_id_order"] = "compact id 1 is the largest instance (descending voxel count, ties by ascending original id)" if c["seg"] else ""
        a["n_instances"] = int(orig.size - 1) if compact is not None else 0
        a["skeleton_subject_ids"] = np.asarray(c["skeleton_subject_ids"], dtype=np.int64)
        for key in ("species", "tissue", "imaging_modality", "citation", "licence", "notes"):
            a[key] = c[key]
    return path, os.path.getsize(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("NEURONS_SOURCE_DATA_ROOT"),
                    help="root of the source data tree (default: $NEURONS_SOURCE_DATA_ROOT)")
    ap.add_argument("--out", default="./em_samples")
    ap.add_argument("--only", nargs="*", default=None, help="sample names; default: all")
    args = ap.parse_args()
    if not args.data_root:
        ap.error("--data-root is required (or set NEURONS_SOURCE_DATA_ROOT)")
    os.makedirs(args.out, exist_ok=True)
    total, rows = 0, []
    for c in CROPS:
        if args.only and c["name"] not in args.only:
            continue
        path, size = write_sample(c, args.data_root, args.out)
        total += size
        rows.append(dict(name=c["name"], file=os.path.basename(path), role=c["role"], bytes=size, voxel_size_zyx_nm=c["voxel_size_zyx_nm"], shape_zyx=c["shape_zyx"],
                         source_raw=c["raw"], source_label=c["seg"], source_offset_zyx=c["offset_zyx"], label_convention=c["label_convention"],
                         skeleton_subject_ids=c["skeleton_subject_ids"], sha256=hashlib.sha256(open(path, "rb").read()).hexdigest()))
        print(f"{os.path.basename(path):18s} {size / 1e6:7.2f} MB  (expected {c['expected_bytes'] / 1e6:.2f})")
    # Merge into an existing manifest: --only must not drop the samples it did not rewrite.
    mpath = os.path.join(args.out, "manifest.json")
    m = json.load(open(mpath)) if os.path.exists(mpath) else dict(layout_version=1, axis_order="zyx", derived=[])
    entries = {r["name"]: r for r in m.get("samples", [])}
    for r in rows:
        entries[r["name"]] = {**entries.get(r["name"], {}), **r}
    order = [c["name"] for c in CROPS]
    m["samples"] = sorted(entries.values(), key=lambda r: order.index(r["name"]) if r["name"] in order else len(order))
    m["total_bytes"] = sum(int(r["bytes"]) for r in m["samples"])
    json.dump(m, open(mpath, "w"), indent=1)
    print(f"total {total / 1e6:.2f} MB -> {args.out}")
