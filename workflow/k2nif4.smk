"""TMNRE + ensemble flow-matching workflow for K2NiF4.

Usage:
    snakemake -s workflow/k2nif4.smk --profile profiles/s3df
"""

import os
import json
from pathlib import Path

# --- Configuration ---
N_SIMS = 1000
PCA_VARIANCE_THRESHOLD = 0.95
PCA_MAX_COMPONENTS = 64
N_OMEGA_SLICES = 10
EPSILON = 1e-6
N_ROUNDS = 8
N_JOBS = 10
N_PER_JOB = 100
N_PROPOSE = N_JOBS * N_PER_JOB
DATASET_CONFIG = "k2nif4"

# K2NiF4 spectra are (n_ei=30, n_eloss=480); after transpose: (n_eloss=480, n_omega=30)
D_OMEGA_MAX = 30

# --- Joint density estimator ---
TMNRE_FINAL_ROUND = N_ROUNDS - 1
N_FINAL_PROPOSE = 100_000
N_FINAL_JOBS = 100
N_FINAL_PER_JOB = N_FINAL_PROPOSE // N_FINAL_JOBS
EMBEDDOR = "col_vit_bench_d128_shallow_narrow"
N_THETA_JOINT = 1_000_000

PARAM_NAMES = "F2_dd F2_dp F4_dd G1_dp G3_dp Gam_c eshift sigma soc_c soc_v_i soc_v_n tenDq"

# --- Ensemble (5-seed FM) ---
SEEDS = [0, 1, 2, 3, 4]
N_TARP_JOBS = 5
N_TARP_PER_JOB = 1000
N_TARP_SAMPLES = 1000
N_TARP_REFERENCES = 100
N_PREDICTIVE = 100
SIGMA_NOM = 0.03
SIGMA_COL = 7  # sigma is at index 7 in K2NiF4 param list
N_ANNOTATE_SAMPLES = 200
ANNOT_DIR = "external/lajer2025Hamiltonian"

results_dir = "results/k2nif4"
joint_dir = f"{results_dir}/joint_estimator"

configfile: "configs/dataset/k2nif4.yaml"

ENSEMBLE_DIR = f"{joint_dir}/ensemble"
TARP_DATA_DIR = f"{results_dir}/tarp_data"
TARP_DATASETS = [f"{TARP_DATA_DIR}/batch_{b}/simulations.h5" for b in range(N_TARP_JOBS)]

# --- Observation file (experimental, converted to standard HDF5) ---
EXP_DATA_FILE = "data/K2NiF4_LH.hdf"
obs_file = f"{results_dir}/obs_experimental.h5"

# --- Reference simulation (for predictive comparisons, NOT for conditioning) ---
REF_DIR = f"{results_dir}/reference"

# --- BO baseline (Lajer et al. 2025) ---
BO_REF_VALUES = [
    9.20203041, 5.62798742, 6.84939655,
    5.34213739, 2.8923174, 0.48720604, -4.37541207, 0.03,
    10.35755004, 0.12224074, 0.08403183, 0.95973945,
]
BO_REF_DIR = f"{results_dir}/bo_reference"


def round_data_files(wildcards):
    """All batched simulation data from rounds 0..r."""
    r = int(wildcards.r)
    files = []
    for prev_r in range(0, r + 1):
        files.extend(
            expand(f"{results_dir}/round_{prev_r}/data/batch_{{batch}}/simulations.h5",
                   batch=range(N_JOBS))
        )
    return files


def prior_bounds_file(round_num):
    if round_num == 0:
        return f"{results_dir}/round_0/prior_bounds.json"
    return f"{results_dir}/round_{round_num - 1}/truncated_bounds.json"


rule all:
    input:
        expand(f"{results_dir}/round_{{r}}/marginals.png", r=range(N_ROUNDS)),
        expand(f"{ENSEMBLE_DIR}/seed_{{seed}}/velocity_net.pt", seed=SEEDS),
        f"{results_dir}/convergence.png",
        f"{ENSEMBLE_DIR}/tarp_coverage.pdf",
        f"{ENSEMBLE_DIR}/marginal_calibration.pdf",
        f"{ENSEMBLE_DIR}/theta_estimates.npy",
        f"{ENSEMBLE_DIR}/l1_distance.json",
        f"{ENSEMBLE_DIR}/posterior_predictive/spectral_mean_l1.json",
        f"{ENSEMBLE_DIR}/posterior_mean/l1_distance.json",
        f"{ENSEMBLE_DIR}/posterior_predictive/predictive_slices_eloss.pdf",
        f"{ENSEMBLE_DIR}/model_comparison/pdf/marginal_comparison.pdf",
        f"{ENSEMBLE_DIR}/model_comparison/pdf/marginal_comparison_single_legend.pdf",
        f"{ENSEMBLE_DIR}/posterior_plots/pdf/posterior_pairplot_viridis.pdf",
        f"{ENSEMBLE_DIR}/spectrum_plots/png/panel_row.png",
        f"{ENSEMBLE_DIR}/nuisance_scan/nuisance_scan_sigma_marginals.pdf",
        f"{ENSEMBLE_DIR}/nuisance_scan/sigma_spectral_grid.pdf",
        f"{ENSEMBLE_DIR}/nuisance_scan/sigma_spectral_grid_fixed_ref.pdf",
        f"{REF_DIR}/annotations.csv",
        f"{ENSEMBLE_DIR}/annotations/annotations.csv",
        f"{ENSEMBLE_DIR}/annotations/annotation_plots/paper_df.png",
        f"{ENSEMBLE_DIR}/annotations/annotation_plots/paper_df.pdf",


# =============================================================================
# Convert experimental data to standard HDF5 for TMNRE conditioning
# =============================================================================

rule convert_experimental_obs:
    """Convert K2NiF4_LH.hdf experimental data to standard HDF5 for TMNRE.

    Uses sbi_maq.data.k2nif4._load_observed() for consistent cropping,
    then transposes from (n_ei=30, n_eloss=480) to (n_eloss=480, n_omega=30).
    """
    input:
        exp_data=EXP_DATA_FILE,
    output:
        obs_h5=obs_file,
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python -c "
import numpy as np, h5py, os
from sbi_maq.data.k2nif4 import _load_observed, ELOSS_BOUNDS
# Load and crop experimental spectrum: (n_ei=30, n_eloss=480)
obs_tensor = _load_observed('{input.exp_data}')
obs = obs_tensor.numpy()
# Transpose to (n_eloss=480, n_omega=30) to match TMNRE summary expectations
obs_t = obs.T  # (n_eloss, n_omega)
# Construct eloss grid (480 points in ELOSS_BOUNDS)
eloss = np.linspace(ELOSS_BOUNDS[0], ELOSS_BOUNDS[1], obs_t.shape[0], dtype=np.float32)
os.makedirs(os.path.dirname('{output.obs_h5}'), exist_ok=True)
with h5py.File('{output.obs_h5}', 'w') as f:
    f.create_dataset('spectra', data=obs_t[np.newaxis].astype(np.float32))
    f.create_dataset('eloss', data=eloss)
print(f'Wrote experimental obs: spectra shape={{obs_t[np.newaxis].shape}}, eloss shape={{eloss.shape}}')
"
        """


rule setup_edrixs:
    output:
        directory("external/edrixs")
    params:
        remote_url="https://github.com/sambklein/edrixs.git",
    shell:
        """
        git clone {params.remote_url} {output}
        """


rule generate_reference_theta:
    """Write atomic reference parameters for the observation simulation."""
    output:
        theta_file=f"{REF_DIR}/reference_theta.npy",
        log_prob_file=f"{REF_DIR}/reference_log_probs.npy",
    params:
        ref_angles=config["data"]["ref_angles"],
    run:
        import numpy as np
        from pathlib import Path
        Path(output.theta_file).parent.mkdir(parents=True, exist_ok=True)
        theta = np.array(params.ref_angles, dtype=np.float32).reshape(1, -1)
        np.save(output.theta_file, theta)
        np.save(output.log_prob_file, np.zeros(1, dtype=np.float32))


rule forward_simulate_reference:
    """Simulate the reference observation spectrum."""
    input:
        theta_file=rules.generate_reference_theta.output.theta_file,
        log_prob_file=rules.generate_reference_theta.output.log_prob_file,
        edrixs_repo=rules.setup_edrixs.output,
    output:
        sim=f"{REF_DIR}/simulations.h5",
        summary=f"{REF_DIR}/simulation_summary.csv",
    params:
        sbi_dir=os.getcwd(),
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.theta_file} \
            --out_dir {params.sbi_dir}/{REF_DIR} \
            --log_prob_file {params.sbi_dir}/{input.log_prob_file} \
            --n_samples 1 \
            --seed 0 \
            --start_index 0 \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """


rule write_bo_ref_thetas:
    """Write BO baseline best-fit parameters (Lajer et al. 2025) to disk."""
    output:
        ref_theta=f"{BO_REF_DIR}/ref_theta.npy",
        ref_lp=f"{BO_REF_DIR}/ref_log_probs.npy",
    run:
        import numpy as np
        from pathlib import Path
        Path(output.ref_theta).parent.mkdir(parents=True, exist_ok=True)
        theta = np.array(BO_REF_VALUES, dtype=np.float32).reshape(1, -1)
        np.save(output.ref_theta, theta)
        np.save(output.ref_lp, np.zeros(1, dtype=np.float32))


rule forward_simulate_bo_ref:
    """Forward-simulate the BO baseline parameter set."""
    input:
        theta_file=rules.write_bo_ref_thetas.output.ref_theta,
        log_prob_file=rules.write_bo_ref_thetas.output.ref_lp,
        edrixs_repo=rules.setup_edrixs.output,
    output:
        sim=f"{BO_REF_DIR}/simulations.h5",
        summary=f"{BO_REF_DIR}/simulation_summary.csv",
    params:
        sbi_dir=os.getcwd(),
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.theta_file} \
            --out_dir {params.sbi_dir}/{BO_REF_DIR} \
            --log_prob_file {params.sbi_dir}/{input.log_prob_file} \
            --n_samples 1 \
            --seed 0 \
            --start_index 0 \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """


rule write_initial_prior_bounds:
    output:
        f"{results_dir}/round_0/prior_bounds.json",
    params:
        dataset_config=DATASET_CONFIG,
        output_path=f"{results_dir}/round_0/prior_bounds.json",
        param_names=PARAM_NAMES,
    shell:
        """
        pixi run python scripts/tmnre_write_prior_bounds.py \
            --dataset_config {params.dataset_config} \
            --output {params.output_path} \
            --param_names {params.param_names}
        """


rule generate_round0_proposal:
    """Sample from the prior for initial round_0 simulations."""
    input:
        bounds=f"{results_dir}/round_0/prior_bounds.json",
    output:
        thetas=f"{results_dir}/round_0/initial_proposal_thetas.npy",
        log_probs=f"{results_dir}/round_0/initial_proposal_log_probs.npy",
    params:
        n_propose=N_PROPOSE,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/tmnre_generate_final_proposal.py \
            --dataset_config {params.dataset_config} \
            --bounds_file {input.bounds} \
            --n_propose {params.n_propose} \
            --output_thetas {output.thetas} \
            --output_log_probs {output.log_probs} \
        """


rule simulate_round0:
    """Simulate from the prior for the initial round, in parallel batches."""
    input:
        proposal_thetas=f"{results_dir}/round_0/initial_proposal_thetas.npy",
        proposal_lps=f"{results_dir}/round_0/initial_proposal_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{results_dir}/round_0/data/batch_{{batch}}/simulations.h5",
    wildcard_constraints:
        batch=r"\d+",
    params:
        sbi_dir=os.getcwd(),
        n_samples=N_PER_JOB,
        start_index=lambda wc: int(wc.batch) * N_PER_JOB,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.proposal_thetas} \
            --out_dir {params.sbi_dir}/{results_dir}/round_0/data/batch_{wildcards.batch} \
            --n_samples {params.n_samples} \
            --seed {wildcards.batch} \
            --start_index {params.start_index} \
            --random_sampling \
            --log_prob_file {params.sbi_dir}/{input.proposal_lps} \
            --current_round 0 \
            --param_names {params.param_names} \
            --transpose \
        && cd {params.sbi_dir}
        """


rule compute_summaries:
    """Compute PCA summaries for TMNRE classifier training."""
    input:
        data=round_data_files,
        obs_file=obs_file,
    output:
        summaries=f"{results_dir}/round_{{r}}/summaries.npz",
    params:
        pca_variance_threshold=PCA_VARIANCE_THRESHOLD,
        pca_max_components=PCA_MAX_COMPONENTS,
        n_omega_slices=N_OMEGA_SLICES,
        d_omega_max=D_OMEGA_MAX,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/tmnre_compute_summaries.py \
            --data_files {input.data} \
            --obs_file {input.obs_file} \
            --output {output.summaries} \
            --pca_variance_threshold {params.pca_variance_threshold} \
            --pca_max_components {params.pca_max_components} \
            --n_omega_slices {params.n_omega_slices} \
            --d_omega_max {params.d_omega_max} \
            --eloss_min 0.5
        """


rule train_and_truncate:
    """Train ratio classifier and truncate prior bounds."""
    input:
        summaries=f"{results_dir}/round_{{r}}/summaries.npz",
        prior_bounds=lambda wc: prior_bounds_file(int(wc.r)),
    output:
        proposal=f"{results_dir}/round_{{r}}/proposal_thetas.npy",
        proposal_lps=f"{results_dir}/round_{{r}}/proposal_log_probs.npy",
        truncated_bounds=f"{results_dir}/round_{{r}}/truncated_bounds.json",
        marginals=f"{results_dir}/round_{{r}}/marginals.png",
    params:
        epsilon=EPSILON,
        n_propose=N_PROPOSE,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=30,
        mem_mb=8000,
    shell:
        """
        pixi run python scripts/tmnre_train_and_truncate.py \
            --summaries {input.summaries} \
            --output_dir {results_dir}/round_{wildcards.r} \
            --prior_bounds_file {input.prior_bounds} \
            --epsilon {params.epsilon} \
            --n_propose {params.n_propose} \
            --dataset_config {params.dataset_config}
        """


rule simulate_round:
    """Simulate from truncated prior for rounds > 0, in parallel batches."""
    input:
        proposal_thetas=lambda wc: f"{results_dir}/round_{int(wc.r) - 1}/proposal_thetas.npy",
        proposal_lps=lambda wc: f"{results_dir}/round_{int(wc.r) - 1}/proposal_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{results_dir}/round_{{r}}/data/batch_{{batch}}/simulations.h5",
    wildcard_constraints:
        r=r"[1-9]\d*",
        batch=r"\d+",
    params:
        sbi_dir=os.getcwd(),
        n_samples=N_PER_JOB,
        start_index=lambda wc: int(wc.batch) * N_PER_JOB,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.proposal_thetas} \
            --out_dir {params.sbi_dir}/{results_dir}/round_{wildcards.r}/data/batch_{wildcards.batch} \
            --n_samples {params.n_samples} \
            --seed {wildcards.batch} \
            --start_index {params.start_index} \
            --random_sampling \
            --log_prob_file {params.sbi_dir}/{input.proposal_lps} \
            --current_round {wildcards.r} \
            --param_names {params.param_names} \
            --transpose \
        && cd {params.sbi_dir}
        """


rule plot_convergence:
    input:
        expand(f"{results_dir}/round_{{r}}/truncated_bounds.json", r=range(N_ROUNDS)),
        f"{results_dir}/round_0/prior_bounds.json",
    output:
        f"{results_dir}/convergence.png",
    shell:
        """
        pixi run python scripts/tmnre_plot_convergence.py \
            --results_dir {results_dir} \
            --n_rounds {N_ROUNDS} \
            --output {output}
        """


# =============================================================================
# Joint density estimator
# =============================================================================

rule generate_final_proposal:
    """Rejection-sample from original prior within truncated bounds."""
    input:
        bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        thetas=f"{joint_dir}/proposal_thetas.npy",
        log_probs=f"{joint_dir}/proposal_log_probs.npy",
    params:
        n_propose=N_FINAL_PROPOSE,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/tmnre_generate_final_proposal.py \
            --dataset_config {params.dataset_config} \
            --bounds_file {input.bounds} \
            --n_propose {params.n_propose} \
            --output_thetas {output.thetas} \
            --output_log_probs {output.log_probs} \
        """


rule simulate_final:
    """Simulate from the restricted prior for joint estimator training."""
    input:
        proposal_thetas=f"{joint_dir}/proposal_thetas.npy",
        proposal_lps=f"{joint_dir}/proposal_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
    wildcard_constraints:
        batch=r"\d+",
    params:
        sbi_dir=os.getcwd(),
        n_samples=N_FINAL_PER_JOB,
        start_index=lambda wc: int(wc.batch) * N_FINAL_PER_JOB,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=120,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.proposal_thetas} \
            --out_dir {params.sbi_dir}/{joint_dir}/data/batch_{wildcards.batch} \
            --n_samples {params.n_samples} \
            --seed {wildcards.batch} \
            --start_index {params.start_index} \
            --random_sampling \
            --log_prob_file {params.sbi_dir}/{input.proposal_lps} \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """




# =============================================================================
# TARP held-out data for ensemble calibration
# =============================================================================

rule generate_tarp_proposal:
    """Sample thetas from the restricted prior for TARP calibration."""
    input:
        bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        thetas=f"{TARP_DATA_DIR}/proposal_thetas.npy",
        log_probs=f"{TARP_DATA_DIR}/proposal_log_probs.npy",
    params:
        n_propose=N_TARP_JOBS * N_TARP_PER_JOB,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/tmnre_generate_final_proposal.py \
            --dataset_config {params.dataset_config} \
            --bounds_file {input.bounds} \
            --n_propose {params.n_propose} \
            --output_thetas {output.thetas} \
            --output_log_probs {output.log_probs} \
            --seed 200 \
        """


rule simulate_tarp_data:
    """Simulate batches for TARP held-out calibration set."""
    input:
        proposal_thetas=f"{TARP_DATA_DIR}/proposal_thetas.npy",
        proposal_lps=f"{TARP_DATA_DIR}/proposal_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{TARP_DATA_DIR}/batch_{{batch}}/simulations.h5",
    wildcard_constraints:
        batch=r"\d+",
    params:
        sbi_dir=os.getcwd(),
        n_samples=N_TARP_PER_JOB,
        start_index=lambda wc: int(wc.batch) * N_TARP_PER_JOB,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.proposal_thetas} \
            --out_dir {params.sbi_dir}/{TARP_DATA_DIR}/batch_{wildcards.batch} \
            --n_samples {params.n_samples} \
            --seed {wildcards.batch} \
            --start_index {params.start_index} \
            --random_sampling \
            --log_prob_file {params.sbi_dir}/{input.proposal_lps} \
            --current_round 0 \
            --param_names {params.param_names} \
            --transpose \
        && cd {params.sbi_dir}
        """


# =============================================================================
# Ensemble (5-seed FM)
# =============================================================================

rule train_joint_fm_seed:
    input:
        datasets=expand(f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
                        batch=range(N_FINAL_JOBS)),
        truncated_bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        model=f"{ENSEMBLE_DIR}/seed_{{seed}}/velocity_net.pt",
        params_json=f"{ENSEMBLE_DIR}/seed_{{seed}}/interest_params.json",
    params:
        measure_dir=lambda wc: f"{ENSEMBLE_DIR}/seed_{wc.seed}",
        dataset_list=lambda wildcards, input: ','.join(input.datasets),
        dataset_config=DATASET_CONFIG,
        embeddor=EMBEDDOR,
        n_theta=N_THETA_JOINT,
    wildcard_constraints:
        seed=r"\d+",
    resources:
        slurm_partition="turing",
        runtime=1920,
        mem_mb=32000,
    shell:
        """
        pixi run python scripts/run_flow_matching.py \
            dataset={params.dataset_config} \
            embeddor={params.embeddor} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            training.n_theta={params.n_theta} \
            training.max_epochs=300 \
            training.schedule_epochs=1000 \
            training.stop_after_epochs=50 \
            training.sbi_lr=1e-3 \
            training.sbi_bs=256 \
            training.from_scratch=true \
            training.encoder_weight_decay=0.01 \
            dataset.data.norm=sum \
            +mc_dropout=false \
            +sample_batch_size=2048 \
            +truncated_bounds={input.truncated_bounds} \
            ++seed={wildcards.seed}
        """


rule sample_ensemble_posterior:
    input:
        model_checkpoints=expand(
            f"{ENSEMBLE_DIR}/seed_{{seed}}/velocity_net.pt", seed=SEEDS),
        datasets=expand(f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
                        batch=range(N_FINAL_JOBS)),
        truncated_bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        theta_estimates=f"{ENSEMBLE_DIR}/theta_estimates.npy",
    params:
        dataset_config=DATASET_CONFIG,
        output_dir=ENSEMBLE_DIR,
        n_theta=N_THETA_JOINT,
        checkpoint_list=lambda wildcards, input: " ".join(input.model_checkpoints),
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
    resources:
        slurm_partition="turing",
        runtime=240,
        mem_mb=64000,
    shell:
        """
        pixi run python scripts/sample_ensemble_posterior.py \
            --model_checkpoints {params.checkpoint_list} \
            --truncated_bounds {input.truncated_bounds} \
            --dataset_config {params.dataset_config} \
            --embeddor {EMBEDDOR} \
            --datasets {params.dataset_list} \
            --output_dir {params.output_dir} \
            --n_theta {params.n_theta}
        """


rule compute_ensemble_calibration:
    input:
        model_checkpoints=expand(
            f"{ENSEMBLE_DIR}/seed_{{seed}}/velocity_net.pt", seed=SEEDS),
        tarp_data=TARP_DATASETS,
        truncated_bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        marginal_calibration=f"{ENSEMBLE_DIR}/marginal_calibration.pdf",
        tarp_coverage=f"{ENSEMBLE_DIR}/tarp_coverage.pdf",
        tarp_summary=f"{ENSEMBLE_DIR}/tarp_summary.json",
        marginal_ranks=f"{ENSEMBLE_DIR}/marginal_ranks.npy",
    params:
        dataset_config=DATASET_CONFIG,
        output_dir=ENSEMBLE_DIR,
        checkpoint_list=lambda wildcards, input: " ".join(input.model_checkpoints),
        tarp_data_list=lambda wildcards, input: " ".join(input.tarp_data),
        n_posterior_samples=N_TARP_SAMPLES,
        n_references=N_TARP_REFERENCES,
    resources:
        slurm_partition="turing",
        runtime=960,
        mem_mb=32000,
    shell:
        """
        pixi run python scripts/compute_ensemble_calibration.py \
            --model_checkpoints {params.checkpoint_list} \
            --held_out_data {params.tarp_data_list} \
            --truncated_bounds {input.truncated_bounds} \
            --dataset_config {params.dataset_config} \
            --embeddor {EMBEDDOR} \
            --output_dir {params.output_dir} \
            --n_posterior_samples {params.n_posterior_samples} \
            --n_references {params.n_references}
        """


rule prepare_ensemble_predictive_thetas:
    input:
        theta_estimates=f"{ENSEMBLE_DIR}/theta_estimates.npy",
        truncated_bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        thetas=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_log_probs.npy",
    params:
        n_predictive=N_PREDICTIVE,
        sigma_nom=SIGMA_NOM,
        sigma_col=SIGMA_COL,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python -c "
import numpy as np, json, os
thetas = np.load('{input.theta_estimates}')
param_names = ['F2_dd', 'F2_dp', 'F4_dd', 'G1_dp', 'G3_dp', 'Gam_c', 'eshift', 'soc_c', 'soc_v_i', 'soc_v_n', 'tenDq']
with open('{input.truncated_bounds}') as f:
    bounds = json.load(f)
mask = np.ones(len(thetas), dtype=bool)
for i, name in enumerate(param_names):
    if name in bounds:
        lo, hi = bounds[name]
        mask &= (thetas[:, i] >= lo) & (thetas[:, i] <= hi)
thetas = thetas[mask]
n_total = len(thetas)
print(f'Rejection sampling: {{mask.sum()}}/{{len(mask)}} samples within restricted prior ({{100*mask.mean():.1f}}%)')
if n_total == 0:
    print('WARNING: No samples within bounds, saving empty arrays')
    os.makedirs(os.path.dirname('{output.thetas}'), exist_ok=True)
    np.save('{output.thetas}', np.zeros((0, 12), dtype=np.float32))
    np.save('{output.log_probs}', np.zeros(0, dtype=np.float32))
else:
    rng = np.random.default_rng(0)
    n_select = min({params.n_predictive}, n_total)
    idx = rng.choice(n_total, size=n_select, replace=False)
    thetas = thetas[idx]
    sigma_col = np.full((len(thetas), 1), {params.sigma_nom}, dtype=np.float32)
    full = np.concatenate([thetas[:, :{params.sigma_col}], sigma_col, thetas[:, {params.sigma_col}:]], axis=1)
    os.makedirs(os.path.dirname('{output.thetas}'), exist_ok=True)
    np.save('{output.thetas}', full.astype(np.float32))
    np.save('{output.log_probs}', np.zeros(len(full), dtype=np.float32))
"
        """


rule simulate_ensemble_predictive:
    input:
        thetas=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{ENSEMBLE_DIR}/posterior_predictive/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=f"{ENSEMBLE_DIR}/posterior_predictive",
        n_samples=N_PREDICTIVE,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.thetas} \
            --log_prob_file {params.sbi_dir}/{input.log_probs} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_samples} \
            --random_sampling \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """


rule compute_ensemble_predictive_l1:
    """Compute L1 distance between posterior predictive and experimental data."""
    input:
        simulations=f"{ENSEMBLE_DIR}/posterior_predictive/simulations.h5",
        obs_file=obs_file,
    output:
        l1=f"{ENSEMBLE_DIR}/l1_distance.json",
    params:
        filter_sigma=SIGMA_NOM,
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/compute_map_l1.py \
            --map_sim {input.simulations} \
            --obs_file {input.obs_file} \
            --output {output.l1} \
            --filter_sigma {params.filter_sigma} \
            --label ensemble
        """


rule compute_spectral_mean:
    input:
        simulations=f"{ENSEMBLE_DIR}/posterior_predictive/simulations.h5",
    output:
        mean_sim=f"{ENSEMBLE_DIR}/posterior_predictive/spectral_mean.h5",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python -c "
import h5py, numpy as np
with h5py.File('{input.simulations}', 'r') as f:
    spectra = f['spectra'][:]
    eloss = f['eloss'][:]
    omega_bounds = f['omega_bounds'][:]
mean_spec = spectra.mean(axis=0, keepdims=True)
with h5py.File('{output.mean_sim}', 'w') as f:
    f.create_dataset('spectra', data=mean_spec)
    f.create_dataset('eloss', data=eloss)
    f.create_dataset('omega_bounds', data=omega_bounds)
"
        """


rule compute_spectral_mean_l1:
    """Compute L1 distance against experimental data."""
    input:
        simulations=f"{ENSEMBLE_DIR}/posterior_predictive/spectral_mean.h5",
        obs_file=obs_file,
    output:
        l1=f"{ENSEMBLE_DIR}/posterior_predictive/spectral_mean_l1.json",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/compute_map_l1.py \
            --map_sim {input.simulations} \
            --obs_file {input.obs_file} \
            --output {output.l1} \
            --label spectral_mean
        """


rule compute_posterior_mean_theta:
    input:
        theta_estimates=f"{ENSEMBLE_DIR}/theta_estimates.npy",
    output:
        thetas=f"{ENSEMBLE_DIR}/posterior_mean/mean_theta.npy",
        log_probs=f"{ENSEMBLE_DIR}/posterior_mean/mean_log_prob.npy",
    params:
        sigma_nom=SIGMA_NOM,
        sigma_col=SIGMA_COL,
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python -c "
import numpy as np, os
thetas = np.load('{input.theta_estimates}')
mean_theta = thetas.mean(axis=0, keepdims=True)
sigma_col = np.full((1, 1), {params.sigma_nom}, dtype=np.float32)
full = np.concatenate([mean_theta[:, :{params.sigma_col}], sigma_col, mean_theta[:, {params.sigma_col}:]], axis=1)
os.makedirs(os.path.dirname('{output.thetas}'), exist_ok=True)
np.save('{output.thetas}', full.astype(np.float32))
np.save('{output.log_probs}', np.zeros(1, dtype=np.float32))
"
        """


rule simulate_posterior_mean:
    input:
        thetas=f"{ENSEMBLE_DIR}/posterior_mean/mean_theta.npy",
        log_probs=f"{ENSEMBLE_DIR}/posterior_mean/mean_log_prob.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{ENSEMBLE_DIR}/posterior_mean/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=f"{ENSEMBLE_DIR}/posterior_mean",
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.thetas} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --log_prob_file {params.sbi_dir}/{input.log_probs} \
            --n_samples 1 \
            --n_plot 1 \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """


rule compute_posterior_mean_l1:
    """Compute L1 distance against experimental data."""
    input:
        simulations=f"{ENSEMBLE_DIR}/posterior_mean/simulations.h5",
        obs_file=obs_file,
    output:
        l1=f"{ENSEMBLE_DIR}/posterior_mean/l1_distance.json",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/compute_map_l1.py \
            --map_sim {input.simulations} \
            --obs_file {input.obs_file} \
            --output {output.l1} \
            --label posterior_mean
        """


rule plot_ensemble_predictive_slices:
    input:
        predictive_sims=f"{ENSEMBLE_DIR}/posterior_predictive/simulations.h5",
        ref_sim=rules.forward_simulate_bo_ref.output.sim,
        datasets=expand(f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
                        batch=range(N_FINAL_JOBS)),
    output:
        eloss_plot=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_slices_eloss.pdf",
        omega_plot=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_slices_omega.pdf",
        eloss_samples=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_slices_eloss_samples.pdf",
        omega_samples=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_slices_omega_samples.pdf",
        mean_2d=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_mean_2d.pdf",
        combined=f"{ENSEMBLE_DIR}/posterior_predictive/predictive_omega_slices_combined.pdf",
    params:
        measure_dir=joint_dir,
        predictive_sim_path=f"{ENSEMBLE_DIR}/posterior_predictive/simulations.h5",
        dataset_list=lambda wildcards, input: ','.join(input.datasets),
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=15,
        mem_mb=32000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/plot_posterior_predictive_slices.py \
            dataset={params.dataset_config} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            dataset.data.norm=sum \
            +predictive_sim_path={params.predictive_sim_path} \
            +ref_sim_path={input.ref_sim} \
            +out_subdir=ensemble/posterior_predictive \
            +is_k2nif4=true \
        """


# =============================================================================
# Final marginals (disabled by default — OOM on large datasets)
# =============================================================================

def all_data_files(wildcards):
    files = []
    for r in range(N_ROUNDS):
        files.extend(
            expand(f"{results_dir}/round_{r}/data/batch_{{batch}}/simulations.h5",
                   batch=range(N_JOBS))
        )
    files.extend(
        expand(f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
               batch=range(N_FINAL_JOBS))
    )
    return files


# =============================================================================
# Sigma-conditioned test (nuisance scan)
# =============================================================================

N_NUISANCE_SCAN = 9
NUISANCE_SCAN_DIR = f"{ENSEMBLE_DIR}/nuisance_scan"

rule nuisance_scan_fm_inference:
    input:
        model_checkpoints=expand(
            f"{ENSEMBLE_DIR}/seed_{{seed}}/velocity_net.pt", seed=SEEDS),
        datasets=expand(f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
                        batch=range(N_FINAL_JOBS)),
        truncated_bounds=f"{results_dir}/round_{TMNRE_FINAL_ROUND}/truncated_bounds.json",
    output:
        scan_plot=f"{NUISANCE_SCAN_DIR}/nuisance_scan_sigma_marginals.pdf",
        scan_samples=f"{NUISANCE_SCAN_DIR}/nuisance_scan_sigma.npz",
        map_thetas=f"{NUISANCE_SCAN_DIR}/sigma_map_thetas.npy",
        map_log_probs=f"{NUISANCE_SCAN_DIR}/sigma_map_log_probs.npy",
        scan_values=f"{NUISANCE_SCAN_DIR}/sigma_scan_values.npy",
        fixed_ref_map_thetas=f"{NUISANCE_SCAN_DIR}/sigma_fixed_ref_map_thetas.npy",
        fixed_ref_map_log_probs=f"{NUISANCE_SCAN_DIR}/sigma_fixed_ref_map_log_probs.npy",
    params:
        dataset_config=DATASET_CONFIG,
        output_dir=NUISANCE_SCAN_DIR,
        checkpoint_list=lambda wildcards, input: " ".join(input.model_checkpoints),
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
        n_scan=N_NUISANCE_SCAN,
        n_posterior_samples=2000,
        embeddor=EMBEDDOR,
        ref_sigma=SIGMA_NOM,
    resources:
        slurm_partition="turing",
        runtime=240,
        mem_mb=32000,
    shell:
        """
        pixi run python scripts/nuisance_scan_fm_inference.py \
            --model_checkpoints {params.checkpoint_list} \
            --truncated_bounds {input.truncated_bounds} \
            --dataset_config {params.dataset_config} \
            --embeddor {params.embeddor} \
            --datasets {params.dataset_list} \
            --output_dir {params.output_dir} \
            --n_scan {params.n_scan} \
            --n_posterior_samples {params.n_posterior_samples} \
            --ref_sigma {params.ref_sigma}
        """


rule nuisance_scan_forward_simulate:
    input:
        theta_file=rules.nuisance_scan_fm_inference.output.map_thetas,
        log_prob_file=rules.nuisance_scan_fm_inference.output.map_log_probs,
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{NUISANCE_SCAN_DIR}/simulations/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=f"{NUISANCE_SCAN_DIR}/simulations",
        n_scan=N_NUISANCE_SCAN,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.theta_file} \
            --log_prob_file {params.sbi_dir}/{input.log_prob_file} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_scan} \
            --n_plot {params.n_scan} \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """


rule nuisance_scan_spectral_grid:
    input:
        simulations=rules.nuisance_scan_forward_simulate.output.simulations,
        scan_values=rules.nuisance_scan_fm_inference.output.scan_values,
        script="scripts/plot_nuisance_scan_spectra_grid.py",
    output:
        grid=f"{NUISANCE_SCAN_DIR}/sigma_spectral_grid.pdf",
    params:
        out_path=f"{NUISANCE_SCAN_DIR}/sigma_spectral_grid.pdf",
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python {input.script} \
            --simulations_file {input.simulations} \
            --scan_values_file {input.scan_values} \
            --out_path {params.out_path} \
        """


rule nuisance_scan_forward_simulate_fixed_ref:
    input:
        theta_file=rules.nuisance_scan_fm_inference.output.fixed_ref_map_thetas,
        log_prob_file=rules.nuisance_scan_fm_inference.output.fixed_ref_map_log_probs,
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{NUISANCE_SCAN_DIR}/simulations_fixed_ref/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=f"{NUISANCE_SCAN_DIR}/simulations_fixed_ref",
        n_scan=N_NUISANCE_SCAN,
        param_names=PARAM_NAMES,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation_general.py \
            --material k2nif4 \
            --theta_file {params.sbi_dir}/{input.theta_file} \
            --log_prob_file {params.sbi_dir}/{input.log_prob_file} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_scan} \
            --n_plot {params.n_scan} \
            --current_round 0 \
            --param_names {params.param_names} \
        && cd {params.sbi_dir}
        """


rule nuisance_scan_spectral_grid_fixed_ref:
    input:
        simulations=rules.nuisance_scan_forward_simulate_fixed_ref.output.simulations,
        scan_values=rules.nuisance_scan_fm_inference.output.scan_values,
        script="scripts/plot_nuisance_scan_spectra_grid.py",
    output:
        grid=f"{NUISANCE_SCAN_DIR}/sigma_spectral_grid_fixed_ref.pdf",
    params:
        out_path=f"{NUISANCE_SCAN_DIR}/sigma_spectral_grid_fixed_ref.pdf",
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python {input.script} \
            --simulations_file {input.simulations} \
            --scan_values_file {input.scan_values} \
            --out_path {params.out_path} \
        """


# =============================================================================
# Ensemble posterior pairplot + spectrum grid
# =============================================================================

rule copy_ensemble_interest_params:
    input:
        params_json=f"{ENSEMBLE_DIR}/seed_0/interest_params.json",
    output:
        params_json=f"{ENSEMBLE_DIR}/interest_params.json",
    shell:
        """
        cp {input.params_json} {output.params_json}
        """


rule plot_ensemble_posterior:
    input:
        theta_estimates=f"{ENSEMBLE_DIR}/theta_estimates.npy",
        params_json=f"{ENSEMBLE_DIR}/interest_params.json",
        ref_theta=f"{BO_REF_DIR}/ref_theta.npy",
        datasets=expand(f"{joint_dir}/data/batch_{{batch}}/simulations.h5",
                        batch=range(N_FINAL_JOBS)),
    output:
        pairplot=f"{ENSEMBLE_DIR}/posterior_plots/pdf/posterior_pairplot_viridis.pdf",
    params:
        measure_dir=ENSEMBLE_DIR,
        dataset_config=DATASET_CONFIG,
        dataset_list=lambda wildcards, input: ','.join(input.datasets),
    resources:
        slurm_partition="turing",
        runtime=30,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/plot_posterior.py \
            dataset={params.dataset_config} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            dataset.data.norm=sum \
            +theta_file={input.theta_estimates} \
            +true_color=tab:orange \
            '+extra_vlines_paths=[{input.ref_theta}]' \
            '+extra_vlines_labels=[Bayesian Opt.]' \
            '+extra_vlines_colors=[tab:green]' \
        """


rule plot_marginal_comparison:
    input:
        theta_a=f"{ENSEMBLE_DIR}/theta_estimates.npy",
        ref_theta=f"{BO_REF_DIR}/ref_theta.npy",
        params_json=f"{ENSEMBLE_DIR}/interest_params.json",
        dataset_meta=f"{joint_dir}/data/batch_0/simulations.h5",
        script="scripts/plot_marginal_comparison.py",
    output:
        png=f"{ENSEMBLE_DIR}/model_comparison/png/marginal_comparison.png",
        pdf=f"{ENSEMBLE_DIR}/model_comparison/pdf/marginal_comparison.pdf",
        pdf_single_legend=f"{ENSEMBLE_DIR}/model_comparison/pdf/marginal_comparison_single_legend.pdf",
    params:
        measure_dir=ENSEMBLE_DIR,
        out_dir=f"{ENSEMBLE_DIR}/model_comparison",
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=30,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python {input.script} \
            dataset={params.dataset_config} \
            'dataset.data.datasets=[{input.dataset_meta}]' \
            measure_dir={params.measure_dir} \
            dataset.data.norm=sum \
            +theta_a_path={input.theta_a} \
            +out_dir={params.out_dir} \
            '+extra_vlines_paths=[{input.ref_theta}]' \
            '+extra_vlines_labels=[Bayesian Opt.]' \
            '+extra_vlines_colors=[tab:green]' \
            '+true_label=Atomic' \
            '+true_color=tab:orange' \
            '+label_a=Posterior' \
        """


rule plot_spectrum_grid:
    input:
        ref_data=rules.forward_simulate_reference.output.sim,
        bo_ref_sim=rules.forward_simulate_bo_ref.output.sim,
        spectral_mean_sim=f"{ENSEMBLE_DIR}/posterior_predictive/spectral_mean.h5",
        posterior_mean_sim=f"{ENSEMBLE_DIR}/posterior_mean/simulations.h5",
        script="scripts/plot_spectra_grid.py",
    output:
        panel_row=f"{ENSEMBLE_DIR}/spectrum_plots/png/panel_row.png",
        ref_spectrum=f"{ENSEMBLE_DIR}/spectrum_plots/png/ref_spectrum.png",
        bo_ref_spectrum=f"{ENSEMBLE_DIR}/spectrum_plots/png/bo_ref_spectrum.png",
        map_spectrum=f"{ENSEMBLE_DIR}/spectrum_plots/png/map_spectrum.png",
        map_simple_spectrum=f"{ENSEMBLE_DIR}/spectrum_plots/png/map_simple_spectrum.png",
    params:
        measure_dir=ENSEMBLE_DIR,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python {input.script} \
            dataset={params.dataset_config} \
            measure_dir={params.measure_dir} \
            +ref_data_path={input.ref_data} \
            +table1_ref_sim_path={input.bo_ref_sim} \
            +map_sim_path={input.spectral_mean_sim} \
            +map_simple_sim_path={input.posterior_mean_sim} \
            +is_k2nif4=true \
        """


# =============================================================================
# Posterior sample annotations
# =============================================================================

K2NIF4_FEATURE_NAMES = "F2_dd F2_dp F4_dd G1_dp G3_dp Gam_c eshift soc_c soc_v_i soc_v_n tenDq"

rule annotate_reference_thetas:
    """Annotate the reference simulation parameters."""
    input:
        ref_thetas=rules.forward_simulate_reference.output.sim,
        edrixs_repo=rules.setup_edrixs.output,
    output:
        f"{REF_DIR}/annotations.csv",
    params:
        sbi_dir=os.getcwd(),
        annot_dir=ANNOT_DIR,
        feature_names=K2NIF4_FEATURE_NAMES,
    resources:
        slurm_partition="turing",
        runtime=15,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {params.annot_dir} && \
        PYTHONPATH=. pixi run --manifest-path={params.sbi_dir}/{input.edrixs_repo}/pixi.toml \
            python annotate_params.py \
                --config-py K2NiF4_config.py \
                --params-file {params.sbi_dir}/{input.ref_thetas} \
                --feature-names {params.feature_names} \
                --output {params.sbi_dir}/{output}
        """


rule annotate_posterior_samples:
    """Annotate ensemble posterior samples with Hamiltonian eigenstate labels."""
    input:
        theta_estimates=f"{ENSEMBLE_DIR}/theta_estimates.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        f"{ENSEMBLE_DIR}/annotations/annotations.csv",
    params:
        sbi_dir=os.getcwd(),
        annot_dir=ANNOT_DIR,
        n_samples=N_ANNOTATE_SAMPLES,
        feature_names=K2NIF4_FEATURE_NAMES,
    resources:
        slurm_partition="turing",
        runtime=120,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {params.annot_dir} && \
        PYTHONPATH=. pixi run --manifest-path={params.sbi_dir}/{input.edrixs_repo}/pixi.toml \
            python annotate_params.py \
                --config-py K2NiF4_config.py \
                --params-file {params.sbi_dir}/{input.theta_estimates} \
                --feature-names {params.feature_names} \
                --num-samples {params.n_samples} \
                --output {params.sbi_dir}/{output}
        """


rule plot_posterior_annotations:
    input:
        post_csv=f"{ENSEMBLE_DIR}/annotations/annotations.csv",
        ref_csv=f"{REF_DIR}/annotations.csv",
    output:
        f"{ENSEMBLE_DIR}/annotations/annotation_plots/paper_df.png",
    params:
        out_dir=lambda wildcards, output: str(Path(output[0]).parent),
        sbi_dir=os.getcwd(),
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python {params.sbi_dir}/{ANNOT_DIR}/plot_annotations.py \
            --csv {params.sbi_dir}/{input.post_csv} \
            --output {params.sbi_dir}/{params.out_dir} \
            --ref-csv {params.sbi_dir}/{input.ref_csv}
        """


rule plot_posterior_annotations_pdf:
    input:
        post_csv=f"{ENSEMBLE_DIR}/annotations/annotations.csv",
        ref_csv=f"{REF_DIR}/annotations.csv",
    output:
        f"{ENSEMBLE_DIR}/annotations/annotation_plots/paper_df.pdf",
    params:
        out_dir=lambda wildcards, output: str(Path(output[0]).parent),
        sbi_dir=os.getcwd(),
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python {params.sbi_dir}/{ANNOT_DIR}/plot_paper_df_pdf.py \
            --csv {params.sbi_dir}/{input.post_csv} \
            --output {params.sbi_dir}/{params.out_dir} \
            --ref-csv {params.sbi_dir}/{input.ref_csv}
        """
