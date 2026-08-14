"""Utilities for building and loading normalizing flow models.

These functions centralise the model architecture definition so that training
scripts and all downstream evaluation scripts build the exact same architecture.
This is especially important when nuisance parameters are used, because the
embedding net is wrapped in a NuisanceConcatEncoder and the state-dict keys
differ from the plain-encoder case.
"""

import torch
import hydra
from omegaconf import OmegaConf
from nflows import distributions
from nflows.flows import Flow
from nflows.transforms.base import CompositeTransform

from sbi_maq.models.base import Encoder, NuisanceConcatEncoder
from sbi_maq.models.flows import (
    make_norm_layer,
    DeconditionedFlow,
    NuisanceDeconditionedFlow,
)
from sbi_maq.priors.uniform import Uniform


def _build_flow_impl(cfg, data, device, nuisance_names, use_nuisance_encoder=True):
    """Core flow construction given an explicit list of nuisance parameter names."""
    nuisance_indices = [data.param_names.index(n) for n in nuisance_names]
    interest_indices = [
        i for i in range(len(data.param_names)) if i not in set(nuisance_indices)
    ]

    embeddor: Encoder = hydra.utils.instantiate(
        cfg.embeddor, context_dims=data.context_dims
    )
    if nuisance_indices and use_nuisance_encoder:
        nuisance_labels = data.labels[:, nuisance_indices]
        embeddor = NuisanceConcatEncoder(
            embeddor,
            nuisance_labels.min(0).values,
            nuisance_labels.max(0).values,
        )
    embeddor.fit_norm(data.images)

    interest_labels = data.labels[:, interest_indices]
    inp_dim = len(interest_indices)
    build_transform = hydra.utils.instantiate(cfg.flow.transform, _partial_=True)
    transform = build_transform(inp_dim=inp_dim, context_dim=embeddor.output_dim)
    norm_bound = OmegaConf.select(cfg, "flow.norm_bound", default=3.5)
    model = Flow(
        transform=CompositeTransform(
            [
                make_norm_layer(interest_labels, bound=norm_bound),
                transform,
            ]
        ),
        distribution=distributions.StandardNormal([inp_dim]),
        embedding_net=embeddor,
    ).to(device)
    return model, interest_indices, nuisance_indices


def build_flow(cfg, data, device):
    """Build a plain-encoder Flow with the interest/nuisance split from cfg.

    Used by ``run_sbi.py``: trains p(θ_interest | x) without conditioning on
    nuisance values. The encoder is a plain (non-nuisance-augmented) network.

    Args:
        cfg:    Hydra DictConfig.
        data:   SBIDataset with .labels, .images, .context_dims, .param_names.
        device: torch.device to move the model to.

    Returns:
        model:            Flow (weights not yet loaded).
        interest_indices: List[int] — indices of interest parameters.
        nuisance_indices: List[int] — indices of nuisance parameters (empty if none).
    """
    _nuisance_names = (
        OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
    )
    return _build_flow_impl(
        cfg,
        data,
        device,
        nuisance_names=_nuisance_names,
        use_nuisance_encoder=False,
    )


def build_nuisance_flow(cfg, data, device):
    """Build a NuisanceConcatEncoder Flow with the interest/nuisance split from cfg.

    Used by ``run_sbi_final.py``: trains p(θ_interest | x, θ_nuisance) by
    wrapping the encoder in NuisanceConcatEncoder.

    Args:
        cfg:    Hydra DictConfig.
        data:   SBIDataset.
        device: torch.device.

    Returns:
        model:            Flow (weights not yet loaded).
        interest_indices: List[int].
        nuisance_indices: List[int].
    """
    _nuisance_names = (
        OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
    )
    return _build_flow_impl(
        cfg, data, device, nuisance_names=_nuisance_names, use_nuisance_encoder=True
    )


def load_flow(cfg, data, device, checkpoint_path):
    """Build the architecture matching the checkpoint and load its weights.

    Inspects the checkpoint's state-dict to determine the exact architecture:

    * ``NuisanceConcatEncoder`` (keys contain ``_embedding_net.base_encoder.*``)
      → build with nuisance split + NuisanceConcatEncoder.
    * Plain encoder, interest-only flow (``_shift`` shape < n_all_params)
      → build with nuisance split per config, plain encoder.
    * Plain encoder, full-param flow (``_shift`` shape == n_all_params)
      → build with all params as interest, no nuisance split.

    Args:
        cfg:             Hydra DictConfig.
        data:            SBIDataset.
        device:          torch.device.
        checkpoint_path: Path to .pt file containing the state dict.

    Returns:
        model:            Flow with loaded weights, set to eval mode.
        interest_indices: List[int].
        nuisance_indices: List[int].
    """
    ckpt = torch.load(checkpoint_path, map_location=device)

    has_nuisance_encoder = any(
        k.startswith("_embedding_net.base_encoder.") for k in ckpt
    )
    ckpt_inp_dim = ckpt["_transform._transforms.0._shift"].shape[0]
    n_all_params = len(data.param_names)

    if has_nuisance_encoder:
        # Scenario 3: NuisanceConcatEncoder — use config nuisance split.
        _nuisance_names = (
            OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
        )
        use_nuisance_encoder = True
    elif ckpt_inp_dim < n_all_params:
        # Scenario 2: plain encoder but interest-only flow — use config nuisance split
        # without wrapping the encoder.
        _nuisance_names = (
            OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
        )
        use_nuisance_encoder = False
    else:
        # Scenario 1: plain encoder, all params — no nuisance split.
        _nuisance_names = []
        use_nuisance_encoder = False

    model, interest_indices, nuisance_indices = _build_flow_impl(
        cfg,
        data,
        device,
        nuisance_names=_nuisance_names,
        use_nuisance_encoder=use_nuisance_encoder,
    )
    model.load_state_dict(ckpt)
    model.eval()
    return model, interest_indices, nuisance_indices


def make_deconditioned_flow(
    model,
    data_obs,
    device,
    prior=None,
    nuisance_indices=None,
    interest_indices=None,
    mask_id: int = 0,
    use_dropout: bool = True,
):
    """Wrap a loaded Flow in the appropriate DeconditionedFlow variant.

    Returns a NuisanceDeconditionedFlow when the model's embedding net is a
    NuisanceConcatEncoder (i.e. the model was trained with nuisance params),
    and a plain DeconditionedFlow otherwise.

    Args:
        model:            Loaded Flow.
        data_obs:         Observation tensor to condition on.
        device:           torch.device.
        prior:            Full prior — required when model has a nuisance encoder.
        nuisance_indices: Indices of nuisance params in the full param vector.
        interest_indices: Indices of interest params in the full param vector.
        mask_id:          Mask index used during training (0 = no mask, 1..N = real
                          masks). Must match the mask applied to data_obs so the
                          encoder receives the correct mask embedding at inference.
        use_dropout:      If True (default), keep encoder in train mode for MC
                          dropout at inference. If False, pre-compute and freeze
                          the observation embedding (deterministic).

    Returns:
        DeconditionedFlow or NuisanceDeconditionedFlow.
    """
    obs_on_device = data_obs.to(device)
    if mask_id > 0:
        _mid = torch.full(
            (obs_on_device.shape[0],), mask_id, dtype=torch.long, device=device
        )
        obs_ctx = (obs_on_device, _mid)
    else:
        obs_ctx = obs_on_device

    if isinstance(model._embedding_net, NuisanceConcatEncoder):
        nuis_bounds = prior.bounds[nuisance_indices]
        nuisance_prior = Uniform(
            low=nuis_bounds[:, 0].float(), high=nuis_bounds[:, 1].float()
        )
        interest_bounds = prior.bounds[interest_indices].float()
        return NuisanceDeconditionedFlow(
            flow=model,
            obs_condition=obs_ctx,
            nuisance_encoder=model._embedding_net,
            nuisance_prior=nuisance_prior,
            interest_bounds=interest_bounds,
            use_dropout=use_dropout,
        )
    return DeconditionedFlow(model, condition=obs_ctx, use_dropout=use_dropout)
