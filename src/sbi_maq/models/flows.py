from nflows import transforms
from nflows.transforms import (
    PointwiseAffineTransform,
    PiecewiseRationalQuadraticCouplingTransform,
)
from nflows.utils import torchutils
from nflows.utils.torchutils import create_alternating_binary_mask
from nflows.nn.nets import ResidualNet
from nflows.flows import Flow
import torch
from torch import nn

from sbi_maq.utils.torch_utils import enable_mc_dropout


def spline_inn(
    inp_dim,
    context_dim=None,
    nodes=128,
    num_blocks=2,
    nstack=3,
    tail_bound=None,
    tails=None,
    num_bins=10,
    input_transform=None,
    output_transform=None,
):
    transform_list = []
    for i in range(nstack):
        # If a tail function is passed apply the same tail bound to every layer, if not then only use the tail bound on
        # the final layer
        tpass = tails
        if tails is not None:
            tb = tail_bound
        else:
            tb = tail_bound if i == 0 else None
        transform_list += [
            transforms.MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
                inp_dim,
                nodes,
                num_blocks=num_blocks,
                tail_bound=tb,
                num_bins=num_bins,
                tails=tpass,
                context_features=context_dim,
            )
        ]
        if (tails is None) and (tail_bound is not None) and (i == nstack - 1):
            transform_list += [
                transforms.standard.PointwiseAffineTransform(
                    -tail_bound, 2 * tail_bound
                )
            ]
        transform_list += [transforms.ReversePermutation(inp_dim)]

    if input_transform is not None:
        transform_list = [input_transform] + transform_list
    if output_transform is not None:
        transform_list = transform_list + [output_transform]

    return transforms.CompositeTransform(transform_list[:-1])


class ConditionalPointwiseAffine(transforms.Transform):
    """Conditional per-dimension affine: context → (scale, shift) applied elementwise."""

    def __init__(self, inp_dim, context_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * inp_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, inputs, context=None):
        params = self.net(context)
        log_scale, shift = params.chunk(2, dim=-1)
        outputs = inputs * torch.exp(log_scale) + shift
        logabsdet = log_scale.sum(dim=-1)
        return outputs, logabsdet

    def inverse(self, inputs, context=None):
        params = self.net(context)
        log_scale, shift = params.chunk(2, dim=-1)
        outputs = (inputs - shift) * torch.exp(-log_scale)
        logabsdet = -log_scale.sum(dim=-1)
        return outputs, logabsdet


def spline_coupling_affine(
    inp_dim,
    context_dim=None,
    nodes=128,
    num_blocks=2,
    nstack=6,
    tail_bound=3.5,
    tails="linear",
    num_bins=10,
    affine_hidden=128,
):
    affine = ConditionalPointwiseAffine(inp_dim, context_dim, hidden_dim=affine_hidden)
    spline_transform = spline_coupling(
        inp_dim,
        context_dim=context_dim,
        nodes=nodes,
        num_blocks=num_blocks,
        nstack=nstack,
        tail_bound=tail_bound,
        tails=tails,
        num_bins=num_bins,
    )
    return transforms.CompositeTransform([affine, spline_transform])


def spline_coupling(
    inp_dim,
    context_dim=None,
    nodes=128,
    num_blocks=2,
    nstack=3,
    tail_bound=3.5,
    tails="linear",
    num_bins=10,
):
    transform_list = []
    for i in range(nstack):
        mask = create_alternating_binary_mask(inp_dim, even=(i % 2 == 0))
        # Capture loop variables for the closure
        _nodes, _num_blocks, _context_dim = nodes, num_blocks, context_dim
        transform_list.append(
            PiecewiseRationalQuadraticCouplingTransform(
                mask=mask,
                transform_net_create_fn=lambda in_f,
                out_f,
                n=_nodes,
                nb=_num_blocks,
                cd=_context_dim: ResidualNet(
                    in_f,
                    out_f,
                    hidden_features=n,
                    num_blocks=nb,
                    context_features=cd,
                ),
                num_bins=num_bins,
                tails=tails,
                tail_bound=tail_bound,
            )
        )
        transform_list.append(transforms.ReversePermutation(inp_dim))
    return transforms.CompositeTransform(transform_list[:-1])


def affine_inn(
    inp_dim,
    context_dim=None,
    nodes=128,
    num_blocks=2,
    nstack=3,
    input_transform=None,
    output_transform=None,
):
    transform_list = []
    for i in range(nstack):
        transform_list += [
            transforms.MaskedAffineAutoregressiveTransform(
                inp_dim,
                nodes,
                num_blocks=num_blocks,
                context_features=context_dim,
            )
        ]
        transform_list += [transforms.ReversePermutation(inp_dim)]

    if input_transform is not None:
        transform_list = [input_transform] + transform_list
    if output_transform is not None:
        transform_list = transform_list + [output_transform]

    return transforms.CompositeTransform(transform_list[:-1])


def make_norm_layer(data, bound, inverse=False):
    # Define a layer that will transform data to [-bound, bound]
    d_min = data.min(axis=0)[0]
    d_max = data.max(axis=0)[0]
    denom = d_max - d_min
    scale = 2 * bound / denom
    shift = scale * d_min + bound
    if inverse:
        # return the inverse transform
        return PointwiseAffineTransform(scale=1 / scale, shift=shift / scale)
    else:
        return PointwiseAffineTransform(scale=scale, shift=-shift)


class FixedObsEmbedding(nn.Module):
    """Embedding net for NuisanceDeconditionedFlow.

    Holds a pre-computed observation embedding as a fixed buffer and combines it with
    live nuisance parameters at call time, returning the full context vector expected
    by the flow transforms.

    Args:
        obs_emb:          [1, embed_dim] pre-computed observation embedding.
        nuisance_encoder: The NuisanceConcatEncoder whose normalize_nuisance method is
                          reused for consistent normalization.
    """

    def __init__(self, obs_emb: torch.Tensor, nuisance_encoder):
        super().__init__()
        self.register_buffer("obs_emb", obs_emb)  # [1, embed_dim]
        self.nuisance_encoder = nuisance_encoder

    def forward(self, nuisance: torch.Tensor) -> torch.Tensor:
        """Return cat([obs_emb, normalize(nuisance)], dim=-1).

        Args:
            nuisance: [n_samples, n_nuisance] nuisance parameter tensor.
        """
        n = nuisance.shape[0]
        obs_expanded = self.obs_emb.expand(n, -1)
        norm_nuisance = self.nuisance_encoder.normalize_nuisance(
            nuisance.to(obs_expanded.device)
        )
        return torch.cat([obs_expanded, norm_nuisance], dim=-1)


class FixedOutout(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.register_buffer("output", output)

    def forward(self, context):
        n_samples = context.shape[0] if context is not None else 1
        return self.output.repeat_interleave(n_samples, 0)


class DeconditionedFlow(Flow):
    """
    Once observation is fixed and model trained, encoding the observation into the flow context is fixed.
    """

    def __init__(self, flow, condition, bounds=None, use_dropout: bool = True):
        self._use_dropout = use_dropout
        if use_dropout:
            # Keep live embedding net for MC dropout
            super().__init__(
                flow._transform,
                flow._distribution,
                embedding_net=nn.Identity(),
            )
            self._live_embedding_net = flow._embedding_net
            enable_mc_dropout(self._live_embedding_net)
            if isinstance(condition, tuple):
                self._obs_condition = condition[0]
                self._obs_mask_id = condition[1]
            else:
                self._obs_condition = condition
                self._obs_mask_id = None
        else:
            super().__init__(
                flow._transform,
                flow._distribution,
                embedding_net=FixedOutout(flow._embedding_net(condition).detach()),
            )
        self.bounds = bounds

    def _get_live_context(self, n: int) -> torch.Tensor:
        """Encode obs with live (dropout-active) embedding net."""
        obs = self._obs_condition
        if self._obs_mask_id is not None:
            obs_batch = (
                obs.expand(n, *obs.shape[1:]),
                self._obs_mask_id.expand(n, *self._obs_mask_id.shape[1:]),
            )
        else:
            obs_batch = obs.expand(n, *obs.shape[1:])
        return self._live_embedding_net(obs_batch)

    def _log_prob(self, inputs, context=None, **kwargs):
        if inputs.dim() == 1:
            inputs = inputs.unsqueeze(0)
        if self._use_dropout:
            _max_gpu_batch = 10_000
            n = inputs.shape[0]
            all_lp = []
            for start in range(0, n, _max_gpu_batch):
                end = min(start + _max_gpu_batch, n)
                embedded_context = self._get_live_context(end - start)
                noise, logabsdet = self._transform(
                    inputs[start:end], context=embedded_context
                )
                log_prob = self._distribution.log_prob(noise, context=embedded_context)
                all_lp.append(log_prob + logabsdet)
            return torch.cat(all_lp, dim=0)
        else:
            embedded_context = self._embedding_net(context)
            noise, logabsdet = self._transform(inputs, context=embedded_context)
            log_prob = self._distribution.log_prob(
                noise, context=embedded_context.repeat(inputs.shape[0], 1)
            )
            return log_prob + logabsdet

    def _is_within_bounds(self, samples):
        """Check if samples are within bounds."""
        if self.bounds is None:
            return torch.ones(samples.shape[0], dtype=torch.bool, device=samples.device)

        within_bounds = torch.all(
            (samples >= self.bounds[:, 0]) & (samples <= self.bounds[:, 1]), dim=-1
        )
        return within_bounds

    def _rejection_sample(self, num_samples, context=None, return_log_prob=False):
        """Rejection sampling helper for bounded sampling."""
        accepted_samples = []
        accepted_log_probs = [] if return_log_prob else None
        total_accepted = 0
        max_iterations = 1000
        iteration = 0

        while total_accepted < num_samples and iteration < max_iterations:
            # Oversample to reduce number of iterations
            batch_size = min((num_samples - total_accepted) * 2, num_samples * 10)

            if return_log_prob:
                batch_samples, batch_log_probs = self._sample_and_log_prob_base(
                    batch_size, context
                )
            else:
                batch_samples = self._sample_base(batch_size, context)
                batch_log_probs = None

            # Filter samples within bounds
            within_bounds = self._is_within_bounds(batch_samples)
            valid_samples = batch_samples[within_bounds]

            # Add to accepted samples
            n_to_add = min(valid_samples.shape[0], num_samples - total_accepted)
            if n_to_add > 0:
                accepted_samples.append(valid_samples[:n_to_add])
                if return_log_prob:
                    valid_log_probs = batch_log_probs[within_bounds]
                    accepted_log_probs.append(valid_log_probs[:n_to_add])
                total_accepted += n_to_add

            iteration += 1

        if total_accepted < num_samples:
            raise RuntimeError(
                f"Could not generate {num_samples} samples within bounds after "
                f"{max_iterations} iterations. Only got {total_accepted} samples."
            )

        samples = torch.cat(accepted_samples, dim=0)

        if return_log_prob:
            log_probs = torch.cat(accepted_log_probs, dim=0)
            return samples, log_probs

        return samples

    def _sample_base(self, num_samples, context):
        """Base sampling without rejection."""
        if self._use_dropout:
            embedded_context = self._get_live_context(num_samples)
            noise = self._distribution.sample(1, context=embedded_context)
            noise = noise.squeeze(1) if noise.dim() == 3 else noise
            samples, _ = self._transform.inverse(noise, context=embedded_context)
            return samples
        return super().sample(num_samples, context=None).squeeze(0)

    def _sample_and_log_prob_base(self, num_samples, context):
        """Base sample_and_log_prob without rejection."""
        if self._use_dropout:
            embedded_context = self._get_live_context(num_samples)
            noise = self._distribution.sample(1, context=embedded_context)
            noise = noise.squeeze(1) if noise.dim() == 3 else noise
            samples, logabsdet = self._transform.inverse(
                noise, context=embedded_context
            )
            log_prob = self._distribution.log_prob(noise, context=embedded_context)
            return samples, log_prob - logabsdet

        embedded_context = self._embedding_net(context)
        noise, log_prob = self._distribution.sample_and_log_prob(
            num_samples, context=context
        )

        if embedded_context is not None:
            embedded_context = torchutils.repeat_rows(
                embedded_context, num_reps=num_samples
            )

        samples, logabsdet = self._transform.inverse(noise, context=embedded_context)

        if embedded_context is not None:
            samples = torchutils.split_leading_dim(samples, shape=[-1, num_samples])
            logabsdet = torchutils.split_leading_dim(logabsdet, shape=[-1, num_samples])

        # Squeeze to get consistent shape
        samples = samples.squeeze(0) if samples.ndim > 2 else samples
        log_probs = (
            (log_prob - logabsdet).squeeze(0)
            if (log_prob - logabsdet).ndim > 1
            else log_prob - logabsdet
        )

        return samples, log_probs

    def sample(self, num_samples: tuple | int, context=None, **kwargs):
        if isinstance(num_samples, tuple):
            num_samples = num_samples[0]

        if self.bounds is None:
            return self._sample_base(num_samples, context)

        return self._rejection_sample(num_samples, context, return_log_prob=False)

    def sample_and_log_prob(self, num_samples, context=None):
        """Generates samples from the flow, together with their log probabilities.

        For flows, this is more efficient than calling `sample` and `log_prob` separately.
        """
        if self.bounds is None:
            return self._sample_and_log_prob_base(num_samples, context)

        return self._rejection_sample(num_samples, context, return_log_prob=True)


class NuisanceDeconditionedFlow(nn.Module):
    """Posterior flow conditioned on a fixed observation, with nuisance params as context.

    After training a flow with NuisanceConcatEncoder, this class wraps it for inference
    on a specific observed dataset. The observation embedding is pre-computed and fixed;
    nuisance parameters are supplied at sample time (or drawn from the prior).

    Supports:
      - ``sample(n, nuisance)``          — p(θ_interest | x_obs, θ_nuisance)
      - ``sample_and_log_prob(n, nuisance)``
      - ``sample_joint(n)``              — draws nuisance from prior, returns both
      - ``log_prob(theta, nuisance)``    — evaluate log p(θ_interest | x_obs, θ_nuisance)

    Args:
        flow:             Trained Flow with a NuisanceConcatEncoder as embedding_net.
        obs_condition:    The observed data tensor (or TensorDict) used to fix the
                          observation embedding.
        nuisance_encoder: The NuisanceConcatEncoder from the trained flow (for
                          normalization and the base encoder).
        nuisance_prior:   A torch Distribution over nuisance parameters, used when
                          nuisance is not supplied to sample / sample_and_log_prob.
        interest_bounds:  Optional [n_interest, 2] tensor of (low, high) bounds for
                          rejection sampling of interest parameters.
    """

    def __init__(
        self,
        flow,
        obs_condition,
        nuisance_encoder,
        nuisance_prior,
        interest_bounds=None,
        use_dropout: bool = True,
    ):
        super().__init__()
        self.use_dropout = use_dropout
        self.nuisance_prior = nuisance_prior
        self.interest_bounds = interest_bounds  # [n_interest, 2] or None

        if use_dropout:
            # Keep live encoder for stochastic obs embedding (MC dropout)
            self._flow_transform = flow._transform
            self._flow_distribution = flow._distribution
            self._nuisance_encoder = nuisance_encoder
            enable_mc_dropout(nuisance_encoder.base_encoder)
            # Store obs as buffer so it moves with .to(device)
            if isinstance(obs_condition, tuple):
                self.register_buffer("_obs_condition", obs_condition[0])
                self.register_buffer("_obs_mask_id", obs_condition[1])
            else:
                self.register_buffer("_obs_condition", obs_condition)
                self._obs_mask_id = None
        else:
            # Pre-compute and freeze the observation embedding (deterministic)
            with torch.no_grad():
                obs_emb = nuisance_encoder.base_encoder(obs_condition).detach()
            self._inner_flow = Flow(
                flow._transform,
                flow._distribution,
                embedding_net=FixedObsEmbedding(obs_emb, nuisance_encoder),
            )

    def _prepare_nuisance(self, n_samples: int, nuisance=None) -> torch.Tensor:
        """Return nuisance tensor of shape [n_samples, n_nuisance], drawing from prior if needed."""
        if nuisance is None:
            nuisance = self.nuisance_prior.sample(n_samples)
        else:
            if nuisance.dim() == 1:
                nuisance = nuisance.unsqueeze(0)
            if nuisance.shape[0] == 1 and n_samples > 1:
                nuisance = nuisance.expand(n_samples, -1)
        return nuisance

    def _is_within_bounds(self, samples: torch.Tensor) -> torch.Tensor:
        if self.interest_bounds is None:
            return torch.ones(samples.shape[0], dtype=torch.bool, device=samples.device)
        bounds = self.interest_bounds.to(samples.device)
        return torch.all((samples >= bounds[:, 0]) & (samples <= bounds[:, 1]), dim=-1)

    def _encode_obs(self, n: int, nuisance: torch.Tensor) -> torch.Tensor:
        """Build context via live encoder (stochastic with dropout)."""
        obs = self._obs_condition
        if self._obs_mask_id is not None:
            obs = (
                obs.expand(n, *obs.shape[1:]),
                self._obs_mask_id.expand(n, *self._obs_mask_id.shape[1:]),
            )
        else:
            obs = obs.expand(n, *obs.shape[1:])
        obs_emb = self._nuisance_encoder.base_encoder(obs)
        norm_nuis = self._nuisance_encoder.normalize_nuisance(nuisance)
        return torch.cat([obs_emb, norm_nuis], dim=-1)

    def _get_device(self):
        if self.use_dropout:
            return self._obs_condition.device
        return next(self._inner_flow.parameters()).device

    def _sample_via_flow(self, n: int, context: torch.Tensor) -> torch.Tensor:
        """Sample from the underlying flow given pre-built context."""
        noise = self._flow_distribution.sample(1, context=context)
        noise = noise.squeeze(1)
        samples, _ = self._flow_transform.inverse(noise, context=context)
        return samples

    def _sample_and_log_prob_via_flow(self, n: int, context: torch.Tensor):
        """Sample + log prob from the underlying flow given pre-built context."""
        noise = self._flow_distribution.sample(1, context=context)
        noise = noise.squeeze(1)
        samples, logabsdet = self._flow_transform.inverse(noise, context=context)
        log_prob = self._flow_distribution.log_prob(noise, context=context)
        if log_prob.dim() > 1:
            log_prob = log_prob.squeeze(1)
        return samples, log_prob - logabsdet

    def sample(self, n_samples: int | tuple, nuisance=None) -> torch.Tensor:
        """Sample interest parameters conditioned on the fixed observation and nuisance.

        Args:
            n_samples: Number of samples to draw (int or single-element tuple).
            nuisance:  [n_nuisance] or [n_samples, n_nuisance] tensor, or None to draw
                       from ``self.nuisance_prior``.

        Returns:
            [n_samples, n_interest] tensor of interest parameter samples.
        """
        if isinstance(n_samples, tuple):
            n_samples = n_samples[0]
        device = self._get_device()
        _max_gpu_batch = 10_000
        if self.interest_bounds is None:
            nuis = self._prepare_nuisance(n_samples, nuisance).to(device)
            chunks = []
            for start in range(0, n_samples, _max_gpu_batch):
                end = min(start + _max_gpu_batch, n_samples)
                nuis_chunk = nuis[start:end]
                if self.use_dropout:
                    ctx = self._encode_obs(end - start, nuis_chunk)
                    chunks.append(self._sample_via_flow(end - start, ctx))
                else:
                    chunks.append(
                        self._inner_flow.sample(1, context=nuis_chunk).squeeze(1)
                    )
            return torch.cat(chunks, dim=0)

        # Rejection sampling to stay within interest-param bounds
        accepted, total = [], 0
        max_iter, it = 1000, 0
        while total < n_samples and it < max_iter:
            batch_size = min((n_samples - total) * 2, _max_gpu_batch)
            nuis_batch = self._prepare_nuisance(
                batch_size,
                nuisance[:1]
                if (nuisance is not None and nuisance.shape[0] != batch_size)
                else nuisance,
            ).to(device)
            if self.use_dropout:
                ctx = self._encode_obs(batch_size, nuis_batch)
                s = self._sample_via_flow(batch_size, ctx)
            else:
                s = self._inner_flow.sample(1, context=nuis_batch).squeeze(1)
            mask = self._is_within_bounds(s)
            valid = s[mask]
            n_add = min(valid.shape[0], n_samples - total)
            if n_add > 0:
                accepted.append(valid[:n_add])
                total += n_add
            it += 1
        if total < n_samples:
            raise RuntimeError(
                f"Could not generate {n_samples} in-bounds samples after {max_iter} iters."
            )
        return torch.cat(accepted, dim=0)

    def sample_and_log_prob(self, n_samples: int | tuple, nuisance=None, context=None):
        """Sample with log probabilities.

        Args:
            n_samples: Number of samples (int or single-element tuple).
            nuisance:  Optional nuisance tensor; drawn from prior if None.
            context:   Ignored (interface compatibility with _threshold_single_flow).

        Returns:
            Tuple of ([n_samples, n_interest], [n_samples]) tensors.
        """
        if isinstance(n_samples, tuple):
            n_samples = n_samples[0]
        device = self._get_device()
        _max_gpu_batch = 10_000
        nuisance = self._prepare_nuisance(n_samples, nuisance).to(device)
        if self.use_dropout:
            all_samples, all_lps = [], []
            for start in range(0, n_samples, _max_gpu_batch):
                end = min(start + _max_gpu_batch, n_samples)
                nuis_chunk = nuisance[start:end]
                ctx = self._encode_obs(end - start, nuis_chunk)
                s, lp = self._sample_and_log_prob_via_flow(end - start, ctx)
                all_samples.append(s)
                all_lps.append(lp)
            return torch.cat(all_samples, dim=0), torch.cat(all_lps, dim=0)
        samples, lps = self._inner_flow.sample_and_log_prob(1, context=nuisance)
        return samples.squeeze(1), lps.squeeze(1)

    def sample_joint(self, n_samples: int, nuisance=None):
        """Sample from the joint p(θ_interest, θ_nuisance | x_obs).

        Nuisance params are drawn from the prior (prior marginalisation) unless
        a specific value is supplied (in which case all interest samples are conditioned
        on that value).

        Returns:
            Tuple of (interest_samples [n_samples, n_interest],
                      nuisance_samples [n_samples, n_nuisance]).
        """
        nuisance_samples = self._prepare_nuisance(n_samples, nuisance).to(
            self._get_device()
        )
        interest_samples = self.sample(n_samples, nuisance=nuisance_samples)
        return interest_samples, nuisance_samples.cpu()

    def log_prob(self, theta: torch.Tensor, nuisance=None) -> torch.Tensor:
        """Evaluate log p(θ_interest | x_obs, θ_nuisance).

        Args:
            theta:    [N, n_interest] or [n_interest] tensor of interest parameters.
            nuisance: [N, n_nuisance] or [1, n_nuisance] tensor, or None for prior draw.

        Returns:
            [N] or scalar log-probability tensor.
        """
        squeezed = theta.dim() == 1
        if squeezed:
            theta = theta.unsqueeze(0)
        n = theta.shape[0]
        _max_gpu_batch = 10_000
        nuisance = self._prepare_nuisance(n, nuisance).to(theta.device)
        if self.use_dropout:
            all_lp = []
            for start in range(0, n, _max_gpu_batch):
                end = min(start + _max_gpu_batch, n)
                ctx = self._encode_obs(end - start, nuisance[start:end])
                noise, logabsdet = self._flow_transform(theta[start:end], context=ctx)
                log_prob = self._flow_distribution.log_prob(noise, context=ctx)
                all_lp.append(log_prob + logabsdet)
            lp = torch.cat(all_lp, dim=0)
        else:
            lp = self._inner_flow.log_prob(theta, context=nuisance)
        return lp.squeeze(0) if squeezed else lp

    def _log_prob(
        self, theta: torch.Tensor, context=None, nuisance=None
    ) -> torch.Tensor:
        """Compatibility shim for get_density_thresholder / find_posterior_peaks.

        When ``nuisance`` is provided it is used directly (deterministic).
        Otherwise draws from ``self.nuisance_prior`` (stochastic MC n=1 estimate).
        ``context`` is accepted for interface compatibility but ignored.
        """
        return self.log_prob(theta, nuisance=nuisance)


class JointNuisanceDeconditionedFlow(nn.Module):
    """Joint (θ_interest, σ) flow with prior-fixed nuisance marginal.

    Wraps a NuisanceDeconditionedFlow to present a full-parameter interface
    where the joint density is p_network(θ|x,σ) × p_prior(σ). This ensures
    the σ-marginal is always the prior by construction.

    Satisfies the interface expected by get_density_thresholder and _sir_sample:
      - sample_and_log_prob(n, context=None)
      - _log_prob(theta_full, context=None)

    Args:
        nuisance_flow:    NuisanceDeconditionedFlow (with fixed obs embedding).
        nuisance_prior:   Distribution over nuisance params (for sampling + log_prob).
        interest_indices: List of indices of interest params in the full param vector.
        nuisance_indices: List of indices of nuisance params in the full param vector.
        n_full_params:    Total number of parameters (interest + nuisance).
    """

    def __init__(
        self,
        nuisance_flow,
        nuisance_prior,
        interest_indices,
        nuisance_indices,
        n_full_params,
    ):
        super().__init__()
        self.nuisance_flow = nuisance_flow
        self.nuisance_prior = nuisance_prior
        self.interest_indices = interest_indices
        self.nuisance_indices = nuisance_indices
        self.n_full_params = n_full_params

    def _assemble_full(
        self, interest: torch.Tensor, nuisance: torch.Tensor
    ) -> torch.Tensor:
        """Assemble full parameter vector from interest and nuisance parts."""
        full = torch.zeros(
            interest.shape[0], self.n_full_params, device=interest.device
        )
        full[:, self.interest_indices] = interest
        full[:, self.nuisance_indices] = nuisance
        return full

    def sample_and_log_prob(self, n_samples: int, context=None):
        """Sample from q(θ,σ|x) = p_network(θ|x,σ) × p_prior(σ).

        Returns:
            Tuple of (full_samples [n_samples, n_full_params], log_probs [n_samples]).
        """
        device = self.nuisance_flow._get_device()
        nuisance = self.nuisance_prior.sample(n_samples).to(device)
        interest, log_network = self.nuisance_flow.sample_and_log_prob(
            n_samples, nuisance=nuisance
        )
        log_prior_sigma = self.nuisance_prior.log_prob(nuisance.cpu()).to(device)
        if log_prior_sigma.dim() > 1:
            log_prior_sigma = log_prior_sigma.sum(-1)
        log_joint = log_network + log_prior_sigma
        full = self._assemble_full(interest, nuisance)
        return full, log_joint

    def _log_prob(self, theta_full: torch.Tensor, context=None) -> torch.Tensor:
        """Evaluate log q(θ,σ|x) = log p_network(θ|x,σ) + log p_prior(σ).

        Args:
            theta_full: [N, n_full_params] full parameter vector.

        Returns:
            [N] log-probability tensor.
        """
        interest = theta_full[:, self.interest_indices]
        nuisance = theta_full[:, self.nuisance_indices]
        log_network = self.nuisance_flow.log_prob(interest, nuisance=nuisance)
        log_prior_sigma = self.nuisance_prior.log_prob(nuisance.cpu()).to(
            interest.device
        )
        if log_prior_sigma.dim() > 1:
            log_prior_sigma = log_prior_sigma.sum(-1)
        return log_network + log_prior_sigma
