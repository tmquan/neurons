"""Regression checks for raw 64-bit instance ids, GPU MWS ties and the TB colour map."""

import numpy as np
import torch

from neurons.callbacks.tensorboard.viz import _label_to_rgb
from neurons.inference.mutex_watershed import mutex_watershed, mws_th
from neurons.metrics.instance import _contingency_table, compute_per_point_ari


def test_contingency_handles_raw_64bit_ids():
    big = np.array([2**62 + 7, 2**62 + 7, 2**62 + 9, 2**62 + 9], dtype=np.uint64)
    small = np.array([1, 1, 2, 2], dtype=np.uint64)
    pred = np.array([5, 5, 6, 6], dtype=np.uint64)
    cont_big, _, _ = _contingency_table(pred, big)
    cont_small, _, _ = _contingency_table(pred, small)
    assert cont_big.shape == cont_small.shape == (2, 2)
    assert np.array_equal(cont_big, cont_small)


def test_ari_is_unchanged_by_relabelling_ids():
    gt = torch.tensor([[1, 1, 2, 2, 3, 3]], dtype=torch.int64)
    pred = torch.tensor([[1, 1, 2, 2, 3, 3]], dtype=torch.int64)
    big = gt * 864691136724259950
    assert compute_per_point_ari(pred, gt) == compute_per_point_ari(pred, big) == 1.0


def test_label_rgb_background_black_for_huge_ids():
    labels = torch.tensor([[[0, 864691136724259950], [864691136724259950, 0]]], dtype=torch.int64)
    rgb = _label_to_rgb(labels)
    assert rgb.shape == (1, 3, 2, 2)
    assert torch.all(rgb[:, :, 0, 0] == 0) and torch.all(rgb[:, :, 1, 1] == 0)
    assert rgb[:, :, 0, 1].sum() > 0


def test_mws_th_tie_is_deterministic_and_matches_reference():
    # Two voxels pull on one node with equal weight: one winner, same result each run.
    aff = torch.zeros(1, 1, 1, 3)
    aff[0, 0, 0, :] = torch.tensor([1.0, 1.0, 0.0])
    offsets = [(0, 0, -1)]
    runs = [mws_th(aff.clone(), offsets, n_pull=1, strides=(1, 1, 1)) for _ in range(3)]
    ref = mutex_watershed(aff.numpy(), offsets, n_pull=1, strides=(1, 1, 1))
    for r in runs:
        assert torch.equal(r, runs[0])
    assert runs[0].numpy().tolist() == ref.tolist()


def test_affinity_mask_drops_edges_whose_partner_is_outside_the_crop():
    from neurons.losses._common import affinity_validity_mask

    fg = torch.ones(1, 10, 1, 1, dtype=torch.bool)
    assert affinity_validity_mask(fg, [(-8, 0, 0)])[0, 0, :, 0, 0].tolist() == [0] * 8 + [1] * 2
    assert affinity_validity_mask(fg, [(8, 0, 0)])[0, 0, :, 0, 0].tolist() == [1] * 2 + [0] * 8


def test_dice_iou_skip_samples_without_foreground():
    from neurons.metrics import compute_per_batch_dice, compute_per_batch_iou

    full = torch.ones(1, 4, 4, 4, dtype=torch.long)
    empty = torch.zeros(1, 4, 4, 4, dtype=torch.long)
    both = torch.cat([full, empty])
    for fn in (compute_per_batch_dice, compute_per_batch_iou):
        assert fn(both, both) == 1.0
        assert fn(empty, empty) != fn(empty, empty)            # NaN: nothing to score
