"""TensorBoard visualisation for the joint reconstruction + segmentation recipe.

:class:`Joint3DImageLogger` is the logger for the two-branch
:class:`~neurons.modules.Joint3DModule`.  Every epoch it captures the first
``ssl`` batch AND the first ``sft`` batch and renders BOTH, each under a
task-namespaced tag ``{stage}/{mode}/{task}/...``.  Validation panels come
from the first batch of each task on this rank only.

* **both branches** -- reconstruction panels, each as the three orthogonal
  planes (``xy`` / ``xz`` / ``yz``) on the 4 nm grid only: the mid-planes.
  A source or target that is coarser than 4 nm is nearest-upsampled onto
  that grid before the plane is drawn.  That resample is display only; the L1 stays on the
  native crop::

      {stage}/automatic/{ssl,sft}/true/image/{xy,xz,yz}    source (degraded on ssl)
      {stage}/automatic/{ssl,sft}/pred/recon/{xy,xz,yz}  raw head on the degraded latent
      {stage}/automatic/{ssl,sft}/pred/Euler/{xy,xz,yz} raw head after Euler
                                                     integration of proj_out
                                                     (logged when weight_dif > 0)
      {stage}/automatic/{ssl,sft}/pred/wan_decoder/{xy,xz,yz}
                                                     DiT latent through the frozen
                                                     preserved original_conv_out
                                                     (diagnostic; skipped when the
                                                     wrapper has no pretrained VAE)
      {stage}/automatic/ssl/true/target/{xy,xz,yz}   clean EM target (recon_image)
      # ssl only.  sft also carries recon_image (native EM) but that panel
      # is not logged.
      {stage}/automatic/{ssl,sft}/volume             text: source volume name(s)

* **sft only** -- the fine head is pooled to the native label grid (matching
  the loss) and the usual segmentation panels are emitted::

      {stage}/automatic/sft/true/label/{xy,xz,yz}   native instance labels
      {stage}/automatic/sft/true/sem/{xy,xz,yz}     sem target (eroded sem_label > 0)
      {stage}/automatic/sft/pred/sem/{xy,xz,yz}     foreground probability (1 = white)
      {stage}/automatic/sft/pred/label/{xy,xz,yz}   Mutex-Watershed instances
      {stage}/automatic/sft/pred/aff/{offset}  all affinity channels (every
                                              offset, pull first), xy slice only

The ``ssl`` branch is label-free, so it shows only the reconstruction panels.
Both branches also log the ``volume`` and ``prompt`` text cards.
"""

from typing import Any, Dict, Optional, Sequence

import pytorch_lightning as pl
import torch
from einops import rearrange, repeat

from neurons.callbacks.tensorboard.tags import TagContext
from neurons.callbacks.tensorboard.viz import (
    _label_to_rgb,
    _normalise,
    _orthogonal_midplanes,
    _orthogonal_texture_planes,
    _resize_2d,
    _to_2d,
)
from neurons.losses import AFFINITY_OFFSETS, N_PULL, offset_names
from neurons.utils.seam import seam_ratio


def _gray3(panel_2d: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] (or [B,H,W]) -> normalised 3-channel grayscale for TB."""
    if panel_2d.dim() == 3:
        panel_2d = panel_2d.unsqueeze(1)
    return repeat(_normalise(panel_2d.float()), "b 1 h w -> b 3 h w")


def _prob3(panel_2d: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] (or [B,H,W]) probabilities -> 3-channel TB image, no stretch.

    Foreground probability 1 is white and 0 is black.  Min-max stretching
    would turn a flat plane (all background, or a uniform probability) black
    and exaggerate noise, so segmentation probabilities are shown as is.
    """
    if panel_2d.dim() == 3:
        panel_2d = panel_2d.unsqueeze(1)
    return repeat(panel_2d.float().clamp(0.0, 1.0), "b 1 h w -> b 3 h w")


def _curated_aff_indices(offsets, n_pull: int) -> list:
    """Affinity channels in display order: every offset, in offset order.

    The offset list already puts the ``n_pull`` pull offsets first, followed
    by the push offsets, so all channels are shown as-is.
    """
    return list(range(len(offsets)))


def _curated_aff_names(offsets, n_pull: int) -> list:
    """Per-offset TB names, numbered by curated display position.

    TensorBoard sorts image panels by tag name, so the curated tags are
    numbered 01, 02, ... in the order given by :func:`_curated_aff_indices`.
    Non-curated offsets keep their offset-index name.  The first ``n_pull``
    curated entries are the pull offsets, so each rank's pull/push kind
    matches its offset.
    """
    curated = _curated_aff_indices(offsets, n_pull)
    display = offset_names([offsets[k] for k in curated], n_pull)
    names = list(offset_names(offsets, n_pull))
    for rank, k in enumerate(curated):
        names[k] = display[rank]
    return names


def _prompt_kw(batch, i: int) -> dict:
    """``{"prompts": [prompt_i]}`` for sample ``i``, or ``{}`` without prompts."""
    prompts = batch.get("prompt") if isinstance(batch, dict) else None
    if not isinstance(prompts, (list, tuple)) or i >= len(prompts):
        return {}
    return {"prompts": [str(prompts[i])]}


def _log_ortho_planes(
    tb, ctx, epoch: int, tag: str, vol: torch.Tensor, fine_size, fracs=None,
    *, colour: bool = False, probability: bool = False,
) -> None:
    """Log the xy / xz / yz planes of ``vol`` on the 4 nm ``fine_size`` grid.

    ``vol`` is ``[B, C, D, H, W]``.  Without ``fracs`` the planes are the
    mid-slices.  With ``fracs`` (from :func:`texture_fracs`) each plane is the
    slice whose neighbouring pixels differ the most.  Multi-channel volumes
    (the Wan decoder's unpatchified RGB) are averaged to one grayscale plane
    before the contrast stretch.  That mean is only a display of an image; a
    packed 12-channel ``conv_out`` has to be unpatchified first.

    ``colour=True`` treats ``vol`` (single channel) as integer instance ids and
    draws each plane with the instance palette instead of grayscale.
    ``probability=True`` shows the values as probabilities in [0, 1] (1 = white)
    without the per-plane contrast stretch.
    """
    planes = (
        _orthogonal_texture_planes(vol, fine_size, fracs)
        if fracs is not None else _orthogonal_midplanes(vol, fine_size)
    )
    for name, plane in planes.items():
        if colour:
            rgb = _label_to_rgb(plane[:, 0].round().long())
        else:
            if plane.shape[1] != 1:
                plane = plane.mean(dim=1, keepdim=True)
            rgb = _prob3(plane) if probability else _gray3(plane)
        tb.add_images(ctx.tag(f"{tag}/{name}"), rgb, global_step=epoch)


def _add_aff_panels(
    tb: Any,
    head: TagContext,
    aff_3d: torch.Tensor,
    indices: Sequence[int],
    *,
    names: Sequence[str],
    mask_2d: torch.Tensor,
    epoch: int,
    tag_prefix: str,
    size: Optional[Sequence[int]] = None,
    frac: Optional[torch.Tensor] = None,
) -> None:
    """Affinity panels for one depth slice (a curated channel subset).

    When ``size=(H, W)`` is given, each panel (and the mask) is upsampled to
    that size so affinity panels match the finest panel on the TB grid.
    ``frac`` (per-sample relative depth in ``[0, 1]``) selects the display
    slice; ``None`` keeps the central slice.
    """
    aff_2d = _to_2d(aff_3d, frac).clamp(0.0, 1.0)
    if size is not None:
        aff_2d = _resize_2d(aff_2d, size, mode="bilinear")
        mask_2d = _resize_2d(mask_2d, size, mode="nearest")
    for k in indices:
        panel = repeat(aff_2d[:, k:k + 1] * mask_2d, "b 1 h w -> b 3 h w")
        tb.add_images(
            head.tag(f"{tag_prefix}/{names[k]}"), panel, global_step=epoch,
        )



class Joint3DImageLogger(pl.Callback):
    """Task-aware TensorBoard logger for :class:`Joint3DModule`.

    Logs **both** branches every epoch: it captures the first ``ssl`` batch and
    the first ``sft`` batch seen, and renders each under a task-namespaced tag
    (``{stage}/{mode}/{ssl|sft}/...``).  ``ssl`` shows reconstruction panels
    only; ``sft`` adds the pooled segmentation panels.

    Panels are captured per task on every rank.  Rank 0 writes them from
    ``on_train_epoch_end`` / ``on_validation_epoch_end``.  The validation hook
    also runs at the end of Lightning's sanity check, so step-0 panels appear
    after sanity validation.
    """

    def __init__(
        self, every_n_epochs: int = 1, max_images: int = 4, spatial_dims: int = 3,
        mode: str = "automatic",
    ) -> None:
        super().__init__()
        self.every_n_epochs = max(every_n_epochs, 1)
        self.max_images = max_images
        self.spatial_dims = spatial_dims
        self.mode = mode

        # First batch of EACH task per epoch, keyed by task name.  Replaces the
        # parent's single first-batch capture so both ssl + sft panels log.
        self._train_batches: Dict[str, Any] = {}
        self._val_batches: Dict[str, Any] = {}
    # ------------------------------------------------------------------
    # Per-task batch capture (all ranks).  Training schedules differ by rank,
    # so each rank may capture a different task.  Pretrain has one task, and
    # the epoch-end panels are ordinary forwards with no cross-rank collective.
    # Validation gives batch k to rank k % world_size, so rank 0 still
    # receives the first batch of the first group.
    # ------------------------------------------------------------------

    @staticmethod
    def _detach_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        return {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    @staticmethod
    def _resolve_autocast_dtype(trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Autocast dtype for the epoch-end viz forward.

        Mirrors the dtype the model actually computes in so the panels
        match training:

        1. the backbone's own ``model._dtype`` (the wrapper sets this to
           bf16/fp16/fp32), else
        2. the trainer's mixed-precision setting (``bf16-mixed`` -> bf16,
           ``16-mixed`` -> fp16), else
        3. bf16 -- a safe default whose wide range never overflows.

        Never defaults to fp16 (the ``torch.amp.autocast`` default on CUDA),
        whose narrow range turns a bf16-trained forward into Inf/NaN.
        """
        model_dtype = getattr(getattr(pl_module, "model", None), "_dtype", None)
        if isinstance(model_dtype, torch.dtype):
            return model_dtype

        precision = str(getattr(trainer, "precision", "")).lower()
        if "bf16" in precision:
            return torch.bfloat16
        if "16" in precision:
            return torch.float16
        return torch.bfloat16

    def _get_tb(self, trainer: pl.Trainer):
        """Return the TensorBoard writer, a rank>0 dummy experiment, or None.

        ``None`` means the trainer has no logger, or ``experiment`` has no
        ``add_images``.  Lightning's TensorBoard logger returns a
        ``_DummyExperiment`` off rank 0; that object still exposes
        ``add_images`` (a no-op), so this is not ``None`` there.
        """
        logger = trainer.logger
        if logger is None:
            return None
        tb = getattr(logger, "experiment", None)
        if tb is None or not hasattr(tb, "add_images"):
            return None
        return tb


    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        t = self._resolve_task(batch.get("task"))
        if t not in self._train_batches:
            self._train_batches[t] = self._detach_batch(batch)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0,
    ) -> None:
        t = self._resolve_task(batch.get("task"))
        if t not in self._val_batches:
            self._val_batches[t] = self._detach_batch(batch)

    @torch.no_grad()
    def on_train_epoch_end(self, trainer, pl_module) -> None:
        self._run_all_tasks(trainer, pl_module, self._train_batches, stage="train")
        self._train_batches = {}

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        self._run_all_tasks(trainer, pl_module, self._val_batches, stage="val")
        self._val_batches = {}

    def _run_all_tasks(self, trainer, pl_module, batches, *, stage: str) -> None:
        epoch = trainer.current_epoch
        if epoch % self.every_n_epochs != 0:
            return
        tb = self._get_tb(trainer)  # SummaryWriter on rank 0; dummy elsewhere
        was_training = pl_module.training
        pl_module.eval()
        try:
            # Sorted key order -> identical forward sequence on every rank.
            for key in sorted(batches):
                self._run_visualization(tb, trainer, pl_module, batches[key], stage=stage)
        finally:
            if was_training:
                pl_module.train()

    def _run_visualization(self, tb, trainer, pl_module, batch, *, stage: str):
        task = self._resolve_task(batch.get("task"))
        device_type = str(pl_module.device).split(":")[0]
        autocast_enabled = device_type == "cuda"
        amp_dtype = self._resolve_autocast_dtype(trainer, pl_module)

        with torch.no_grad(), torch.amp.autocast(
            device_type=device_type, enabled=autocast_enabled, dtype=amp_dtype,
        ):
            images = batch["image"].to(pl_module.device)
            if images.dim() == self.spatial_dims + 1:
                images = rearrange(images, "b ... -> b 1 ...")
            n = min(images.shape[0], self.max_images)
            fwd_module = getattr(trainer, "model", None) or pl_module
            head = torch.cat(
                [fwd_module(images[i:i + 1], **_prompt_kw(batch, i)) for i in range(n)], dim=0,
            ).float()

            # Frozen Wan-decoder diagnostic: decode the model's latent through
            # the preserved ``original_conv_out`` (the pretrained Wan conv,
            # frozen; the decoder's live ``conv_out`` is ``Identity``).
            # Diagnostic only -- ``original_conv_out`` is never optimised.
            # Run per-image on ALL ranks (collective-consistent with the head
            # forward above; ``wan_decoder_output`` is a ``@torch.no_grad``
            # method).  Returns ``None`` on wrappers without a pretrained VAE
            # (e.g. the random-init standalone DiT), in which case the panel is
            # simply skipped.
            wan_fn = getattr(getattr(pl_module, "model", None), "wan_decoder_output", None)
            wan_rgb = None
            if callable(wan_fn):
                wan_parts = [wan_fn(images[i:i + 1]) for i in range(n)]
                if all(p is not None for p in wan_parts):
                    wan_rgb = torch.cat(wan_parts, dim=0).float()

            # pred/Euler: integrate proj_out from the degraded latent, then
            # the same task head. pred/recon (``head`` above) stays the
            # degraded-latent readout. Both run on every rank.
            few_raw = None
            crit_cfg = getattr(pl_module, "criterion", None)
            few_fn = getattr(getattr(pl_module, "model", None), "few_step_reconstruct", None)
            field_w = float(getattr(crit_cfg, "weight_dif", 0.0) or 0.0)
            diffusion_steps = int(getattr(crit_cfg, "diffusion_steps", 1) or 1)
            # Euler costs diffusion_steps DiT forwards per sample: draw it only on validation epochs.
            n_val = getattr(trainer, "check_val_every_n_epoch", 1) or 1
            euler_epoch = trainer.sanity_checking or (pl_module.current_epoch + 1) % n_val == 0   # Lightning validates then
            if callable(few_fn) and field_w > 0 and diffusion_steps > 0 and euler_epoch:
                few_parts = [
                    few_fn(images[i:i + 1], steps=diffusion_steps, **_prompt_kw(batch, i))
                    for i in range(n)
                ]
                few_head = torch.cat(few_parts, dim=0).float()
                raw_slice = getattr(crit_cfg, "raw_slice", None)
                few_raw = few_head[:, raw_slice] if raw_slice is not None else few_head[:, -1:]

        if tb is None:  # no image logger: forward done, nothing to write
            return

        crit = pl_module.criterion
        # Namespace every panel by task -> {stage}/{mode}/{ssl|sft}/... so the
        # ssl and sft renders coexist in TensorBoard instead of overwriting.
        # Textured val panels add the dataset: ``.../ssl/SNEMI3D/...``.
        head_name = task
        ctx = TagContext(stage=stage, mode=self.mode, head=head_name)
        epoch = pl_module.current_epoch

        # Per-sample display depth for the sft segmentation panels: the z-slice
        # with the most semantic foreground (a RELATIVE depth in [0, 1]).  The
        # fixed central slice can be empty / fully eroded on sparse or
        # thin-structure crops (e.g. MICrONS neurites, or a single near-solid
        # instance) even when the 3-D target is non-empty, showing up as a
        # misleading all-black true/sem panel.  _best_depth_frac falls back PER
        # SAMPLE from sem_label to the pristine label whenever a given sample's
        # sem_label is empty on every slice.  A relative depth maps onto both
        # the fine grid and the coarser native label grid.  Source and target
        # EM panels are the orthogonal mid-planes, not this slice.  ssl carries
        # no seg target -> None.
        frac_z = (
            self._best_depth_frac(batch, pl_module, n) if task == "sft" else None
        )

        # Record which source volume(s) the panels came from, so a black/odd
        # panel can be traced to a specific volume.  TensorBoard image cards
        # can't carry dynamic titles, so this logs a sibling text card under
        # the same task namespace (``{stage}/{mode}/{task}/volume``).
        vols = batch.get("volume")
        if vols is not None:
            if isinstance(vols, str):
                vols = [vols]
            shown = [str(v) for v in list(vols)[:n]]
            # De-duplicate while preserving order (volume-balance mode draws a
            # batch from one volume; resolution/subset mode may mix several).
            uniq = list(dict.fromkeys(shown))
            tb.add_text(ctx.tag("volume"), ", ".join(uniq), global_step=epoch)
        # Logged for debugging; the same prompt also conditions the network.
        prompts = batch.get("prompt")
        if prompts is not None:
            if isinstance(prompts, str):
                prompts = [prompts]
            shown = list(dict.fromkeys(str(p) for p in list(prompts)[:n]))
            tb.add_text(ctx.tag("prompt"), ", ".join(shown), global_step=epoch)

        # 4 nm display grid: the network input.  Source and target mid-planes
        # are drawn only on this grid; a coarser recon target is nearest-
        # upsampled per plane for display.  That image is not the L1 target.
        # Seg panels still share the fine in-plane size so labels line up with xy.
        fine_size = tuple(int(s) for s in images.shape[-3:])
        target_hw = (fine_size[1], fine_size[2])
        fracs = None  # mid-planes; texture-picked planes are no longer selected

        # ---- reconstruction panels (both branches) ----
        # Orthogonal planes: xy (fixed z), xz (fixed y), yz (fixed x).
        # Textured val panels use the slice with the strongest membranes.
        _log_ortho_planes(tb, ctx, epoch, "true/image", images[:n], fine_size, fracs)
        raw = head[:, crit.raw_slice][:n]               # [n,1,D,H,W] linear
        _log_ortho_planes(tb, ctx, epoch, "pred/recon", raw, fine_size, fracs)
        if few_raw is not None:
            _log_ortho_planes(
                tb, ctx, epoch, "pred/Euler", few_raw[:n], fine_size, fracs,
            )
        # Wan-decoder diagnostic (frozen ``original_conv_out``).
        # Unpatchified RGB [n,3,D,H,W] in [-1,1]; each plane is collapsed
        # to grayscale. Not the training reconstruction.
        if wan_rgb is not None:
            _log_ortho_planes(
                tb, ctx, epoch, "pred/wan_decoder", wan_rgb[:n], fine_size, fracs,
            )
        # ssl only.  ``recon_image`` is the clean EM on its own grid, which is
        # often coarser than the 4 nm source; ``_log_ortho_planes`` nearest-
        # upsamples each plane onto that grid.  sft also stores ``recon_image`` (the
        # native EM, captured before the input is resampled) and this logger
        # does not draw it.
        recon_t = batch.get("recon_image")
        if recon_t is not None and task == "ssl":
            recon_t = recon_t.to(pl_module.device)
            if recon_t.dim() == self.spatial_dims + 1:
                recon_t = rearrange(recon_t, "b ... -> b 1 ...")
            _log_ortho_planes(
                tb, ctx, epoch, "true/target", recon_t[:n], fine_size, fracs,
            )

        # ---- segmentation panels (sft only) ----
        if task == "sft" and "label" in batch:
            self._log_seg_panels(
                tb, ctx, pl_module, head, batch, n, target_hw, frac_z=frac_z,
                fine_size=fine_size, fracs=fracs,
            )

    def _per_z_foreground(self, batch, key, pl_module, n):
        """``[n, D]`` per-z foreground voxel counts for ``batch[key]``, or
        ``None`` if the key is absent / not a 3-D volume tensor."""
        t = batch.get(key)
        if t is None:
            return None
        s = t.to(pl_module.device)
        if s.dim() == self.spatial_dims + 2:      # [B,1,D,H,W] -> [B,D,H,W]
            s = rearrange(s, "b 1 ... -> b ...")
        if s.dim() != self.spatial_dims + 1:      # expect [B,D,H,W]
            return None
        fg = (s[:n] > 0).float()
        if fg.shape[1] <= 1:
            return None
        return fg.flatten(2).sum(-1)              # [n, D]

    def _best_depth_frac(self, batch, pl_module, n):
        """Per-sample relative depth (``[0, 1]``) of the z-slice with the most
        semantic foreground, used to slice-pick the sft panels.

        Prefers the eroded ``sem_label`` (the actual sem target) per sample,
        but falls back to the instance ``label`` **per sample** (not just when
        the key is entirely absent) whenever ``sem_label`` has zero foreground
        on every slice for that particular sample -- e.g. a thin/sheet-like
        single instance whose boundary erosion wipes out most cross-sections.
        Without this, ``argmax`` over an all-zero row silently picks index 0,
        an arbitrary slice that is usually empty for `true/sem` even though
        the (pristine) label clearly has content nearby -- the "still black
        semantic on a single-instance crop" symptom. Returns ``None`` (=>
        central slice) when no usable target is present or every slice is
        empty for every sample.
        """
        per_z_sem = self._per_z_foreground(batch, "sem_label", pl_module, n)
        per_z_label = self._per_z_foreground(batch, "label", pl_module, n)
        per_z = per_z_sem if per_z_sem is not None else per_z_label
        if per_z is None:
            return None
        depth = per_z.shape[1]

        if per_z_sem is not None and per_z_label is not None:
            empty = ~torch.any(per_z_sem > 0, dim=1)
            if bool(empty.any()):
                per_z = per_z.clone()
                per_z[empty] = per_z_label[empty]

        if not torch.any(per_z > 0):
            return None                           # empty target -> central slice
        return per_z.argmax(dim=1).float() / (depth - 1)

    def _log_seg_panels(
        self, tb, ctx, pl_module, head, batch, n, target_hw=None, frac_z=None,
        *, fine_size=None, fracs=None,
    ):
        epoch = pl_module.current_epoch
        crit = pl_module.criterion
        labels = batch["label"].to(pl_module.device)
        if labels.dim() == self.spatial_dims + 2:
            labels = rearrange(labels, "b 1 ... -> b ...")
        labels = labels[:n]

        # Pool the fine head to the native label grid (matches the loss).
        pooled = crit._pool_to(head[:n], labels.shape[-3:])

        # Tile-lattice monitor on the FINE grid (pooling to the label grid blurs
        # a period-16 pattern): mean squared one-voxel difference across 16-voxel
        # seams / inside tiles.  ~1 is clean; the lattice run measured 2 or more.
        seam_patch = getattr(crit, "seam_patch", (16, 16, 16))
        for name, sl in (("aff", crit.aff_slice), ("sem", crit.sem_slice)):
            tb.add_scalar(
                ctx.tag(f"pred/{name}/seam_ratio"),
                seam_ratio(head[:n, sl], seam_patch), epoch,
            )

        # True instance labels.  (nearest upsample -> no label-colour blending.)
        ortho = fine_size is not None
        if ortho:
            _log_ortho_planes(
                tb, ctx, epoch, "true/label", labels.unsqueeze(1).float(),
                fine_size, fracs, colour=True,
            )
        else:
            labels_2d = rearrange(
                _to_2d(rearrange(labels, "b ... -> b 1 ..."), frac_z),
                "b 1 ... -> b ...",
            )
            tb.add_images(
                ctx.tag("true/label"),
                _resize_2d(_label_to_rgb(labels_2d.long()), target_hw, mode="nearest")
                if target_hw else _label_to_rgb(labels_2d.long()),
                global_step=epoch,
            )

        # Ground-truth foreground the sem head is trained on.  Uses the eroded
        # ``sem_label`` (boundary_target: semantic) when present so the panel
        # matches the actual target -- thin membrane gaps; else the instance
        # foreground.
        sem_src = batch.get("sem_label")
        if sem_src is not None:
            sem_src = sem_src.to(pl_module.device)
            if sem_src.dim() == self.spatial_dims + 2:
                sem_src = rearrange(sem_src, "b 1 ... -> b ...")
            sem_src = sem_src[:n]
        else:
            sem_src = labels
        gt_sem = rearrange((sem_src > 0).float(), "b ... -> b 1 ...")
        # Foreground (sem) prediction.
        sem = pooled[:, crit.sem_slice].sigmoid()
        if ortho:
            _log_ortho_planes(tb, ctx, epoch, "true/sem", gt_sem.float(), fine_size, fracs,
                              probability=True)
            _log_ortho_planes(tb, ctx, epoch, "pred/sem", sem.float(), fine_size, fracs,
                              probability=True)
        else:
            gt_sem_panel = _prob3(_to_2d(gt_sem, frac_z))
            if target_hw:
                gt_sem_panel = _resize_2d(gt_sem_panel, target_hw)
            tb.add_images(ctx.tag("true/sem"), gt_sem_panel, global_step=epoch)
            sem_panel = _prob3(_to_2d(sem, frac_z))
            if target_hw:
                sem_panel = _resize_2d(sem_panel, target_hw)
            tb.add_images(ctx.tag("pred/sem"), sem_panel, global_step=epoch)

        # Affinity channels (all offsets) + Mutex-Watershed instances.
        agg = getattr(pl_module, "agglomerator", None)
        offsets = getattr(agg, "offsets", AFFINITY_OFFSETS) if agg else AFFINITY_OFFSETS
        n_pull = getattr(agg, "n_pull", N_PULL) if agg else N_PULL
        aff = pooled[:, crit.aff_slice].float().sigmoid()
        names = _curated_aff_names(offsets, n_pull)
        # Same xy section as the true/label, true/sem and pred/sem xy planes:
        # those use the texture fraction (or the mid-slice), not ``frac_z``.
        # A different depth per sample makes the affinity tiles look like
        # they belong to other samples of the batch.
        if ortho:
            aff_frac = fracs["xy"] if fracs is not None else None
        else:
            aff_frac = frac_z
        mask_2d = torch.ones_like(_to_2d(aff[:, :1], aff_frac))
        # Every affinity offset (pull first, then push): one panel per channel.
        _add_aff_panels(
            tb, ctx, aff, _curated_aff_indices(offsets, n_pull),
            names=names, mask_2d=mask_2d, epoch=epoch, tag_prefix="pred/aff",
            size=target_hw, frac=aff_frac,
        )

        if agg is not None and self.spatial_dims == 3:
            if getattr(agg, "gate_with_sem", True):
                thr = getattr(agg, "sem_gate_threshold", 0.5)
                sem_fg = sem[:, 0] > thr
            else:
                sem_fg = None
            seg_3d = agg(aff, sem_fg)
            if ortho:
                _log_ortho_planes(
                    tb, ctx, epoch, "pred/label", seg_3d.unsqueeze(1).float(),
                    fine_size, fracs, colour=True,
                )
            else:
                seg_2d = rearrange(
                    _to_2d(rearrange(seg_3d, "b ... -> b 1 ..."), frac_z),
                    "b 1 ... -> b ...",
                )
                seg_rgb = _label_to_rgb(seg_2d.long())
                if target_hw:
                    seg_rgb = _resize_2d(seg_rgb, target_hw, mode="nearest")
                tb.add_images(ctx.tag("pred/label"), seg_rgb, global_step=epoch)

    @staticmethod
    def _resolve_task(task: Any) -> str:
        if isinstance(task, str):
            return task
        if isinstance(task, (list, tuple)) and task:
            return str(task[0])
        return "sft"


__all__ = ["Joint3DImageLogger"]
