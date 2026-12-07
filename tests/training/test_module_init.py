"""BaseCircuitModule (merged with the old BackboneModule): token handling and optimizer split."""

import torch

from neurons.modules.joint3d import Joint3DModule


class _Tiny(torch.nn.Module):
    def __init__(self, hf_token=None, **kw):
        super().__init__()
        self.seen_token = hf_token
        self.dit = torch.nn.Linear(4, 4)
        self.head = torch.nn.Linear(4, 4)


class _TinyModule(Joint3DModule):
    _model_cls = _Tiny


def _module():
    return _TinyModule(
        model_config={"hf_token": "secret"},
        optimizer_config={"lr": 1e-3, "dit_backbone_lr": 1e-5, "weight_decay": 0.1,
                          "scheduler": {"type": None}},
        loss_config={"seg": {"offsets": [[1, 0, 0], [0, 1, 0]]}},
        training_config={},
    )


def test_hf_token_reaches_model_but_not_hparams():
    m = _module()
    assert m.model.seen_token == "secret"
    assert "hf_token" not in m.hparams["model_config"]


def test_optimizer_splits_dit_from_rest():
    m = _module()
    opt = m.configure_optimizers()
    lrs = {g["lr"] for g in opt.param_groups}
    assert lrs == {1e-5, 1e-3}
    dit_ids = {id(p) for p in m.model.dit.parameters()}
    for g in opt.param_groups:
        in_dit = {id(p) in dit_ids for p in g["params"]}
        assert len(in_dit) == 1 and (g["lr"] == 1e-5) == in_dit.pop()
    assert m._dit_param_ids == dit_ids
