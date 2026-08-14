# Add to src/sbi_maq/data/__init__.py or create src/sbi_maq/data/types.py
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
import numpy as np
import torch

from torch.utils.data import Dataset


class TensorDict(dict):
    """
    Dictionary wrapper that adds PyTorch device management semantics.

    Allows moving all tensors in a dict to a device using .to() method,
    following standard PyTorch conventions.
    """

    def to(self, device: torch.device | str) -> "TensorDict":
        """
        Move all tensors in dict to specified device.

        Args:
            device: torch.device or string (e.g., 'cuda', 'cpu')

        Returns:
            New TensorDict with all tensors on the device
        """
        if isinstance(device, str):
            device = torch.device(device)

        new_dict = TensorDict()
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                new_dict[key] = value.to(device)
            else:
                new_dict[key] = value
        return new_dict

    def cpu(self) -> "TensorDict":
        """Move all tensors to CPU."""
        return self.to("cpu")

    def repeat_interleave(self, repeats: int, dim: int = 0) -> "TensorDict":
        new_dict = TensorDict()
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                new_dict[key] = value.repeat_interleave(repeats, dim=dim)
            else:
                new_dict[key] = value
        return new_dict

    def squeeze(self, dim=None) -> "TensorDict":
        new_dict = TensorDict()
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                new_dict[key] = (
                    value.squeeze(dim) if dim is not None else value.squeeze()
                )
            else:
                new_dict[key] = value
        return new_dict

    def abs(self) -> "TensorDict":
        new_dict = TensorDict()
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                new_dict[key] = value.abs()
            else:
                new_dict[key] = value
        return new_dict

    def sum(self, dim=None, keepdim: bool = False) -> torch.Tensor:
        """Sum each modality over all non-batch dims, accumulate across modalities → [N]."""
        result = None
        for value in self.values():
            if isinstance(value, torch.Tensor):
                # Flatten spatial/feature dims regardless of rank (1D curves vs 2D images)
                s = value.flatten(1).sum(1)
                result = s if result is None else result + s
        return result

    def __sub__(self, other: "TensorDict | torch.Tensor") -> "TensorDict":
        new_dict = TensorDict()
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                other_val = other[key] if isinstance(other, TensorDict) else other
                new_dict[key] = value - other_val
            else:
                new_dict[key] = value
        return new_dict

    def __len__(self) -> int:
        """Return sample count (first tensor's batch size), not number of modalities."""
        for value in self.values():
            if isinstance(value, torch.Tensor):
                return value.shape[0]
        return 0

    @classmethod
    def __torch_function__(cls, func, _types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func is torch.abs:
            return args[0].abs()
        raise TypeError(f"TensorDict does not support torch function {func}")

    def cuda(self, device: int | None = None) -> "TensorDict":
        """Move all tensors to GPU."""
        if device is not None:
            return self.to(f"cuda:{device}")
        return self.to("cuda")

    def __getitem__(self, key_or_slice):
        """Support both dict-style key access and tensor-style index/slice."""
        if isinstance(key_or_slice, str):
            return super().__getitem__(key_or_slice)
        new_dict = TensorDict()
        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                new_dict[key] = value[key_or_slice]
            else:
                new_dict[key] = value
        return new_dict


@dataclass
class SBIDataset:
    """
    Container for SBI training data.
    Assuming everything will fit in memory.
    """

    images: Union[torch.Tensor, TensorDict]
    labels: torch.Tensor
    weights: torch.Tensor
    param_names: List[str]
    data_obs: Optional[Union[torch.Tensor, TensorDict]] = None
    ref_angles: Optional[torch.Tensor] = None
    sim_imgs: Optional[Union[torch.Tensor, TensorDict]] = None
    true_params: Optional[torch.Tensor] = None
    ref_samples: Optional[torch.Tensor] = None
    ref_couplings: Optional[torch.Tensor] = None
    norm: str = "none"
    d_omega_slice: int | None = None

    def normalize(self, spectra: np.ndarray) -> np.ndarray:
        """Slice then normalize raw spectra to match training preprocessing.

        Args:
            spectra: numpy array of shape [..., n_eloss, n_omega_full]
        Returns:
            Processed array of shape [..., n_eloss, d_omega_slice] (or unchanged last dim if no slice).
        """
        if self.d_omega_slice is not None:
            spectra = spectra[..., : self.d_omega_slice]
        if self.norm == "none":
            return spectra
        elif self.norm == "sum":
            return spectra / spectra.sum(axis=(-2, -1), keepdims=True)
        elif self.norm == "max":
            return spectra / spectra.max(axis=(-2, -1), keepdims=True)
        else:
            raise ValueError(f"Unknown norm type: {self.norm}")

    def __post_init__(self):
        """Normalize tensor dimensions after initialization"""
        # # If getting dicts of length 1, convert to single tensor (not multi-modal)
        # if isinstance(self.images, dict) and len(self.images) == 1:
        #     self.images = list(self.images.values())[0]
        # if isinstance(self.data_obs, dict) and len(self.data_obs) == 1:
        #     self.data_obs = list(self.data_obs.values())[0]
        # if isinstance(self.sim_imgs, dict) and len(self.sim_imgs) == 1:
        #     self.sim_imgs = list(self.sim_imgs.values())[0]

        # Convert dict to TensorDict if needed
        if isinstance(self.images, dict) and not isinstance(self.images, TensorDict):
            self.images = TensorDict(self.images)
        if isinstance(self.data_obs, dict) and not isinstance(
            self.data_obs, TensorDict
        ):
            self.data_obs = TensorDict(self.data_obs)
        if isinstance(self.sim_imgs, dict) and not isinstance(
            self.sim_imgs, TensorDict
        ):
            self.sim_imgs = TensorDict(self.sim_imgs)

        # Handle images
        # TODO: this does nothing currently?
        self._handle_images(self.images)
        # Handle data_obs
        self.data_obs = self._handle_data_obs(self.data_obs)

        # Ensure ref_angles has batch dimension
        if self.ref_angles is not None and self.ref_angles.dim() == 1:
            self.ref_angles = self.ref_angles.unsqueeze(0)

        # Ensure sim_imgs has channel dimension if present
        # if self.sim_imgs is not None and self.sim_imgs.dim() == 3:
        #     self.sim_imgs = self.sim_imgs.unsqueeze(1)
        if self.sim_imgs is not None:
            self._handle_images(self.sim_imgs)

        if self.ref_samples is not None:
            self._handle_images(self.ref_samples)

        # Ensure true_params has batch dimension if present
        if self.true_params is not None and self.true_params.dim() == 1:
            self.true_params = self.true_params.unsqueeze(0)

    @property
    def context_dims(self) -> Union[List, Dict[str, List]]:
        """Get image context dimensions (computed from images)"""
        if isinstance(self.images, TensorDict):
            return {key: list(self.images[key].shape[1:]) for key in self.images}
        else:
            return list(self.images.shape[1:])

    def _handle_images(self, images):
        """Handle normalization for different input types"""
        if isinstance(images, TensorDict):
            # Multi-modal: normalize each modality separately
            for key in images:
                if images[key].dim() == 3:
                    images[key] = images[key].unsqueeze(1)
        elif isinstance(images, torch.Tensor):
            # Single tensor
            if images.dim() == 3:
                images = images.unsqueeze(1)

    def _handle_data_obs(self, data_obs):
        """Handle normalization for different input types"""

        def add_dims(tensor):
            if tensor.dim() == 1:
                return tensor.unsqueeze(0)
            if tensor.dim() == 2:
                return tensor.unsqueeze(0)
            return tensor

        if isinstance(data_obs, TensorDict):
            # Multi-modal: normalize each modality separately
            for key in data_obs:
                data_obs[key] = add_dims(data_obs[key])
        elif isinstance(data_obs, torch.Tensor):
            # Single tensor
            data_obs = add_dims(data_obs)
        return data_obs


class SbiTorchDataset(Dataset):
    """
    PyTorch Dataset wrapper for SBIDataset.

    Handles both single-modal (Tensor) and multi-modal (Dict[str, Tensor]) images.
    Returns (label, image, weight) triples, or (label, image, nuisance, weight) when
    nuisance params are provided (for nuisance-conditioned flow training).
    """

    def __init__(
        self,
        thetas: torch.Tensor,
        images: Union[torch.Tensor, TensorDict],
        weights: torch.Tensor,
        device: torch.device = torch.device("cpu"),
        nuisance: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            thetas:   [N, n_params] interest parameter labels.
            images:   [N, C, H, W] or TensorDict of observations.
            weights:  [N] importance weights.
            device:   Device for tensors.
            nuisance: Optional [N, n_nuisance] nuisance parameter tensor. When provided,
                      __getitem__ returns a 4-tuple including the nuisance row.
        """
        self.thetas = thetas.to(device)
        self.weights = weights.to(device)
        self.images = images.to(device)
        self.nuisance = nuisance.to(device) if nuisance is not None else None
        self.device = device
        self.is_multimodal = isinstance(images, TensorDict)

        # Validate lengths match
        if self.is_multimodal:
            # Check all modalities have same length
            lengths = [len(v) for v in images.values()]
            assert all(ll == lengths[0] for ll in lengths), (
                "All modalities must have same length"
            )
            self.length = lengths[0]
        else:
            self.length = len(images)

        assert len(thetas) == self.length, "Labels and images length mismatch"
        if self.nuisance is not None:
            assert len(nuisance) == self.length, "Nuisance and images length mismatch"

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        """
        Get a single sample with weight.

        Returns:
            Without nuisance — (label, image, weight)
            With nuisance    — (label, image, nuisance, weight)
        """
        if self.is_multimodal:
            image = TensorDict(
                {key: self.images[key][idx] for key in self.images.keys()}
            )
        else:
            image = self.images[idx]

        label = self.thetas[idx]
        weight = self.weights[idx]

        if self.nuisance is not None:
            return label, image, self.nuisance[idx], weight
        return label, image, weight
