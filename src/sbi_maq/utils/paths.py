# TODO: ideally would make this script obsolete
import logging
import h5py
import re


# Set up logging
log = logging.getLogger(__name__)


def identify_dataset_rounds(dataset_paths, initial_data_path):
    """Identify rounds from HDF5 metadata first, then path inference."""
    rounds = []

    for path in dataset_paths:
        # Try HDF5 metadata first
        try:
            with h5py.File(path, "r") as f:
                if "round_number" in f.attrs:
                    rounds.append(int(f.attrs["round_number"]))
                    continue
        except Exception as e:
            log.warning(f"Could not read metadata from {path}: {e}")

        # Fallback to path inference
        if path == initial_data_path:
            rounds.append(-1)
        else:
            match = re.search(r"round_(\d+)", path)
            if match:
                rounds.append(int(match.group(1)))
            else:
                log.warning(f"Could not determine round for {path}, assuming 0")
                rounds.append(0)

    return rounds
