# Encoder comparison for flow matching on TMNRE-restricted prior data.
#
# Trains flow matching models with representative encoders on 100k simulations
# from the TMNRE-restricted prior (results/nips3/joint_estimator/data/).
#
# Evaluates via:
#   1. TARP calibration (on 5k held-out simulations)
#   2. Posterior predictive L1
#
# Additionally trains 5-seed ensembles for multiple architectures to compare
# ensemble calibration quality.
#
# Run with:
#   snakemake -s workflow/tmnre_encoder_fm.smk --profile profiles/s3df

import os

wildcard_constraints:
    encoder=r"[^/]+",
    mode=r"[^/]+",

configfile: "configs/dataset/edrixs.yaml"

DATASET_CONFIG = "edrixs_atomic_nuisance"
D_OMEGA_MAX = 40
OBS_FILE = "data/NiPS3v2.numpy"

results_dir = "results/nips3_encoders"
source_dir = "results/nips3/joint_estimator"
ref_sim = "results/nips3/joint_estimator/ensemble/table1_reference/simulations.h5"
TRUNCATED_BOUNDS = "results/nips3/round_7/truncated_bounds.json"

# 100k training set from nips3 joint estimator
N_TRAIN_JOBS = 100
TRAIN_DATASETS = [f"{source_dir}/data/batch_{b}/simulations.h5" for b in range(N_TRAIN_JOBS)]

# TARP held-out data (separate 5k)
N_TARP_JOBS = 5
N_TARP_PER_JOB = 1000
tarp_data_dir = f"{results_dir}/tarp_data"
TARP_DATASETS = [f"{tarp_data_dir}/batch_{b}/simulations.h5" for b in range(N_TARP_JOBS)]

# Benchmark encoders (architecturally distinct classes)
ENCODERS = [
    "pca_mlp_bench",
    "mlp_bench",
    "cnn_bench",
    "cnn_col_vit_bench",
    "col_vit_bench",
    "col_vit_bench_d128",
    "col_vit_bench_d128_shallow",
    "col_vit_bench_d128_shallow_narrow",
    "row_vit_bench",
]

# Seed study: d128 ViT across 5 seeds
SEED_ENCODER = "col_vit_bench_d128"
SEEDS = [0, 1, 2, 3, 4]

# Ensemble architecture comparison
ENSEMBLE_ENCODERS = ["col_vit_bench_d128", "mlp_bench", "pca_mlp_bench"]

# Inference modes
MODES = ["deterministic"]

ENCODERS_STR = " ".join(ENCODERS)

# Training config
N_THETA = 1_000_000
MAX_EPOCHS = 300
MAX_SCHEDULE_EPOCHS = 1000
MLP_ENCODER_WEIGHT_DECAY = 0.1

# Posterior predictive config
N_PREDICTIVE = 100
SIGMA_NOM = 0.033
SIGMA_COL = 6

# TARP config
N_TARP_SAMPLES = 1000
N_TARP_REFERENCES = 100


# ===================================================================
# Top-level target
# ===================================================================

rule all:
    input:
        # TARP calibration for all encoder × mode combinations
        expand(f"{results_dir}/{{encoder}}/{{mode}}/tarp_coverage.pdf",
               encoder=ENCODERS, mode=MODES),
        f"{results_dir}/tarp_comparison.png",
        # Posterior predictive for all encoder × mode combinations
        expand(f"{results_dir}/{{encoder}}/{{mode}}/l1_distance.json",
               encoder=ENCODERS, mode=MODES),
        expand(f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_slices_eloss.pdf",
               encoder=ENCODERS, mode=MODES),
        f"{results_dir}/l1_comparison.png",
        # Posterior sharpness for all encoder × mode combinations
        expand(f"{results_dir}/{{encoder}}/{{mode}}/sharpness.json",
               encoder=ENCODERS, mode=MODES),
        f"{results_dir}/sharpness_comparison.png",
        # Seed study: d128 ViT trained with different seeds
        expand(f"{results_dir}/seed_study/seed_{{seed}}/deterministic/theta_estimates.npy",
               seed=SEEDS),
        f"{results_dir}/seed_study/seed_marginals.png",
        # Ensemble calibration (pooled posterior from all seeds)
        f"{results_dir}/seed_study/ensemble/marginal_calibration.pdf",
        f"{results_dir}/seed_study/ensemble/tarp_coverage.pdf",
        # Ensemble posterior predictive
        f"{results_dir}/seed_study/ensemble/l1_distance.json",
        f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_slices_eloss.pdf",
        # Ensemble architecture comparison
        expand(f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/tarp_coverage.pdf",
               encoder=ENSEMBLE_ENCODERS),
        f"{results_dir}/ensemble_comparison/ensemble_tarp_comparison.png",
        # Ensemble posterior predictive per encoder architecture
        expand(f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/l1_distance.json",
               encoder=ENSEMBLE_ENCODERS),
        expand(f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_slices_eloss.pdf",
               encoder=ENSEMBLE_ENCODERS),
        # Impact analysis: G3_dp scan for narrow model
        f"{results_dir}/col_vit_bench_d128_shallow_narrow/deterministic/impact_G3_dp/impact_slices.png",
        f"{results_dir}/col_vit_bench_d128_shallow_narrow/deterministic/impact_G3_dp/impact_slices_domega.png",


# ===================================================================
# Simulator setup
# ===================================================================

rule setup_edrixs:
    output:
        directory("external/edrixs")
    params:
        remote_url="https://github.com/sambklein/edrixs.git",
    shell:
        """
        git clone {params.remote_url} {output}
        """


# ===================================================================
# Data generation: 5k held-out data for TARP calibration
# ===================================================================

rule generate_tarp_proposal:
    """Sample 5k thetas from the restricted prior for TARP calibration."""
    input:
        bounds=TRUNCATED_BOUNDS,
    output:
        thetas=f"{tarp_data_dir}/proposal_thetas.npy",
        log_probs=f"{tarp_data_dir}/proposal_log_probs.npy",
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
            --seed 200
        """


rule simulate_tarp_data:
    """Simulate batches for TARP held-out calibration set."""
    input:
        proposal_thetas=f"{tarp_data_dir}/proposal_thetas.npy",
        proposal_lps=f"{tarp_data_dir}/proposal_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{tarp_data_dir}/batch_{{batch}}/simulations.h5",
    wildcard_constraints:
        batch=r"\d+",
    params:
        sbi_dir=os.getcwd(),
        n_samples=N_TARP_PER_JOB,
        start_index=lambda wc: int(wc.batch) * N_TARP_PER_JOB,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation.py \
            --theta_file {params.sbi_dir}/{input.proposal_thetas} \
            --log_prob_file {params.sbi_dir}/{input.proposal_lps} \
            --out_dir {params.sbi_dir}/{tarp_data_dir}/batch_{wildcards.batch} \
            --n_samples {params.n_samples} \
            --seed {wildcards.batch} \
            --start_index {params.start_index} \
            --random_sampling \
            --current_round 0 \
        && cd {params.sbi_dir}
        """


# ===================================================================
# Flow matching training: one per encoder (shared across modes)
# ===================================================================

rule train_fm_encoder:
    """Train flow matching with a given encoder on the 100k dataset."""
    input:
        datasets=TRAIN_DATASETS,
    output:
        model=f"{results_dir}/{{encoder}}/velocity_net.pt",
    params:
        measure_dir=lambda wildcards: f"{results_dir}/{wildcards.encoder}",
        n_theta=N_THETA,
        max_epochs=MAX_EPOCHS,
        schedule_epochs=MAX_SCHEDULE_EPOCHS,
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
        truncated_bounds=TRUNCATED_BOUNDS,
        # Exact match, not substring: pca_mlp_bench projects from <=256 PCA
        # components rather than raw pixels, so it does not need the extra
        # regularisation, and matching it here would diverge from
        # tmnre_encoder_flow.smk and break the cross-workflow comparison.
        encoder_wd=lambda wildcards: MLP_ENCODER_WEIGHT_DECAY if wildcards.encoder == "mlp_bench" else 0.01,
    resources:
        slurm_partition="turing",
        runtime=1920,
        mem_mb=32000,
    shell:
        """
        pixi run python scripts/run_flow_matching.py \
            dataset={params.dataset_config} \
            embeddor={wildcards.encoder} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            training.n_theta={params.n_theta} \
            training.max_epochs={params.max_epochs} \
            training.schedule_epochs={params.schedule_epochs} \
            training.stop_after_epochs=50 \
            training.sbi_lr=1e-3 \
            training.sbi_bs=256 \
            training.from_scratch=true \
            training.encoder_weight_decay={params.encoder_wd} \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +mc_dropout=false \
            +sample_batch_size=2048 \
            +truncated_bounds={params.truncated_bounds} \
        """


# ===================================================================
# Posterior sampling: one per encoder × mode
# ===================================================================

rule sample_posterior:
    """Sample posterior conditioned on observed data (deterministic or mc_dropout)."""
    input:
        model=f"{results_dir}/{{encoder}}/velocity_net.pt",
        datasets=TRAIN_DATASETS,
    output:
        theta_estimates=f"{results_dir}/{{encoder}}/{{mode}}/theta_estimates.npy",
    params:
        measure_dir=lambda wildcards: f"{results_dir}/{wildcards.encoder}",
        output_dir=lambda wildcards: f"{results_dir}/{wildcards.encoder}/{wildcards.mode}",
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
        truncated_bounds=TRUNCATED_BOUNDS,
        n_theta=N_THETA,
        mc_dropout=lambda wildcards: "true" if wildcards.mode == "mc_dropout" else "false",
    resources:
        slurm_partition="turing",
        runtime=120,
        mem_mb=16000,
    shell:
        """
        mkdir -p {params.output_dir} && \
        ln -sf $(realpath {params.measure_dir}/best_flow_matching.pt) {params.output_dir}/best_flow_matching.pt && \
        pixi run python scripts/run_flow_matching.py \
            dataset={params.dataset_config} \
            embeddor={wildcards.encoder} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.output_dir} \
            training.n_theta={params.n_theta} \
            training.max_epochs=1 \
            training.stop_after_epochs=1 \
            training.sbi_lr=1e-3 \
            training.sbi_bs=256 \
            training.from_scratch=false \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +mc_dropout={params.mc_dropout} \
            +sample_batch_size=2048 \
            +truncated_bounds={params.truncated_bounds}
        """


# ===================================================================
# TARP calibration: one per encoder × mode
# ===================================================================

rule compute_tarp:
    """Compute TARP calibration on held-out simulation data."""
    input:
        model=f"{results_dir}/{{encoder}}/velocity_net.pt",
        tarp_data=TARP_DATASETS,
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        coverage=f"{results_dir}/{{encoder}}/{{mode}}/tarp_coverage.pdf",
        summary=f"{results_dir}/{{encoder}}/{{mode}}/tarp_summary.json",
        credibility=f"{results_dir}/{{encoder}}/{{mode}}/tarp_credibility.npy",
        marginal_calibration=f"{results_dir}/{{encoder}}/{{mode}}/marginal_calibration.pdf",
        marginal_ranks=f"{results_dir}/{{encoder}}/{{mode}}/marginal_ranks.npy",
    params:
        dataset_config=DATASET_CONFIG,
        d_omega_max=D_OMEGA_MAX,
        output_dir=lambda wildcards: f"{results_dir}/{wildcards.encoder}/{wildcards.mode}",
        tarp_data_list=lambda wildcards, input: " ".join(input.tarp_data),
        mc_dropout=lambda wildcards: "--mc_dropout" if wildcards.mode == "mc_dropout" else "",
        n_posterior_samples=N_TARP_SAMPLES,
        n_references=N_TARP_REFERENCES,
    resources:
        slurm_partition="turing",
        runtime=480,
        mem_mb=32000,
    shell:
        """
        pixi run python scripts/compute_tarp_calibration.py \
            --model_checkpoint {input.model} \
            --held_out_data {params.tarp_data_list} \
            --truncated_bounds {input.truncated_bounds} \
            --dataset_config {params.dataset_config} \
            --embeddor {wildcards.encoder} \
            --output_dir {params.output_dir} \
            --n_posterior_samples {params.n_posterior_samples} \
            --n_references {params.n_references} \
            --d_omega_slice {params.d_omega_max} \
            {params.mc_dropout}
        """


rule collect_tarp_results:
    """Aggregate TARP results into a comparison plot."""
    input:
        summaries=expand(f"{results_dir}/{{encoder}}/{{mode}}/tarp_summary.json",
                         encoder=ENCODERS, mode=MODES),
        credibilities=expand(f"{results_dir}/{{encoder}}/{{mode}}/tarp_credibility.npy",
                             encoder=ENCODERS, mode=MODES),
    output:
        plot=f"{results_dir}/tarp_comparison.png",
        table=f"{results_dir}/tarp_comparison.csv",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    run:
        import csv
        import json
        import os
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        rows = []

        for mode_idx, mode in enumerate(MODES):
            ax = axes[mode_idx]
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
            for encoder in ENCODERS:
                cred = np.load(f"{results_dir}/{encoder}/{mode}/tarp_credibility.npy")
                with open(f"{results_dir}/{encoder}/{mode}/tarp_summary.json") as f:
                    summary = json.load(f)
                sorted_cred = np.sort(cred)
                ecdf = np.arange(1, len(cred) + 1) / len(cred)
                ax.plot(sorted_cred, ecdf, lw=1.5, label=f"{encoder} ({summary['area_deviation']:.3f})")
                rows.append({
                    "encoder": encoder,
                    "mode": mode,
                    "area_deviation": summary["area_deviation"],
                })
            ax.set_xlabel("Credibility level")
            ax.set_ylabel("Fraction of test points")
            ax.set_title(f"TARP — {mode}")
            ax.legend(fontsize=7)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(output.plot, dpi=150)
        plt.close(fig)

        rows.sort(key=lambda r: r["area_deviation"])
        with open(output.table, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["encoder", "mode", "area_deviation"])
            writer.writeheader()
            writer.writerows(rows)


# ===================================================================
# Posterior predictive: prepare thetas, simulate, compute L1, plot
# ===================================================================

rule prepare_predictive_thetas:
    """Rejection-sample within restricted prior, insert sigma, subsample for simulation."""
    input:
        theta_estimates=f"{results_dir}/{{encoder}}/{{mode}}/theta_estimates.npy",
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        thetas=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_log_probs.npy",
    params:
        n_predictive=N_PREDICTIVE,
        sigma_nom=SIGMA_NOM,
        sigma_col=SIGMA_COL,
    shell:
        """
        pixi run python -c "
import numpy as np, json, os
thetas = np.load('{input.theta_estimates}')
param_names = ['F2_dd', 'F2_dp', 'F4_dd', 'G1_dp', 'G3_dp', 'Gam_c', 'soc_c', 'soc_v_i', 'soc_v_n', 'tenDq', 'xoffset']
with open('{input.truncated_bounds}') as f:
    bounds = json.load(f)
# Rejection sample: keep only samples within restricted prior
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
    # Insert sigma at column {params.sigma_col}
    sigma_col = np.full((len(thetas), 1), {params.sigma_nom}, dtype=np.float32)
    full = np.concatenate([thetas[:, :{params.sigma_col}], sigma_col, thetas[:, {params.sigma_col}:]], axis=1)
    os.makedirs(os.path.dirname('{output.thetas}'), exist_ok=True)
    np.save('{output.thetas}', full.astype(np.float32))
    np.save('{output.log_probs}', np.zeros(len(full), dtype=np.float32))
"
        """


rule simulate_predictive:
    """Forward-simulate posterior samples through EDRIXS."""
    input:
        thetas=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=lambda wildcards: f"{results_dir}/{wildcards.encoder}/{wildcards.mode}/posterior_predictive",
        n_samples=N_PREDICTIVE,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation.py \
            --theta_file {params.sbi_dir}/{input.thetas} \
            --log_prob_file {params.sbi_dir}/{input.log_probs} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_samples} \
            --random_sampling \
            --current_round 0 \
        && cd {params.sbi_dir}
        """


rule compute_predictive_l1:
    """Compute L1 distance between posterior predictive simulations and observed data."""
    input:
        simulations=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/simulations.h5",
        obs_file=OBS_FILE,
    output:
        l1=f"{results_dir}/{{encoder}}/{{mode}}/l1_distance.json",
        residual=f"{results_dir}/{{encoder}}/{{mode}}/l1_distance_residual.npy",
    params:
        d_omega_max=D_OMEGA_MAX,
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
            --d_omega_slice {params.d_omega_max} \
            --filter_sigma {params.filter_sigma} \
            --label {wildcards.encoder}_{wildcards.mode}
        """


rule plot_predictive_slices:
    """Plot posterior predictive slices vs observed for this encoder × mode."""
    input:
        predictive_sims=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/simulations.h5",
        ref_sim=ref_sim,
        datasets=TRAIN_DATASETS,
    output:
        eloss_plot=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_slices_eloss.pdf",
        omega_plot=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_slices_omega.pdf",
        eloss_samples=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_slices_eloss_samples.pdf",
        omega_samples=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_slices_omega_samples.pdf",
        mean_2d=f"{results_dir}/{{encoder}}/{{mode}}/posterior_predictive/predictive_mean_2d.pdf",
    params:
        measure_dir=lambda wildcards: f"{results_dir}/{wildcards.encoder}",
        predictive_sim_path=lambda wildcards: f"{results_dir}/{wildcards.encoder}/{wildcards.mode}/posterior_predictive/simulations.h5",
        dataset_list=lambda wildcards, input: ','.join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=15,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/plot_posterior_predictive_slices.py \
            dataset={params.dataset_config} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +predictive_sim_path={params.predictive_sim_path} \
            +ref_sim_path={input.ref_sim} \
            +out_subdir={wildcards.mode}/posterior_predictive \
        """


# ===================================================================
# Results collection: L1 comparison across encoders × modes
# ===================================================================

rule collect_l1_results:
    """Aggregate L1 distances into a ranked bar chart."""
    input:
        l1s=expand(f"{results_dir}/{{encoder}}/{{mode}}/l1_distance.json",
                   encoder=ENCODERS, mode=MODES),
    output:
        plot=f"{results_dir}/l1_comparison.png",
        table=f"{results_dir}/l1_comparison.csv",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    run:
        import csv
        import json
        import os
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = []
        for encoder in ENCODERS:
            for mode in MODES:
                l1_path = f"{results_dir}/{encoder}/{mode}/l1_distance.json"
                with open(l1_path) as f:
                    data = json.load(f)
                rows.append({
                    "encoder": encoder,
                    "mode": mode,
                    "l1_mean": data["l1_mean"],
                    "l1_best": data["l1_best"],
                    "l1_median": data.get("l1_median", data["l1_mean"]),
                })

        rows.sort(key=lambda r: r["l1_mean"])

        with open(output.table, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["encoder", "mode", "l1_mean", "l1_best", "l1_median"])
            writer.writeheader()
            writer.writerows(rows)

        fig, ax = plt.subplots(figsize=(12, 5))
        labels = [f"{r['encoder']}\n({r['mode']})" for r in rows]
        means = [r["l1_mean"] for r in rows]
        bests = [r["l1_best"] for r in rows]
        x = range(len(labels))
        ax.bar(x, means, alpha=0.7, label="Mean L1")
        ax.scatter(x, bests, color="red", zorder=5, s=30, label="Best L1")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("L1 distance to observed")
        ax.set_title("Flow matching encoder comparison — posterior predictive L1 (lower is better)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output.plot, dpi=150)
        plt.close(fig)


# ===================================================================
# Posterior sharpness: 90% CI width / prior range
# ===================================================================

rule compute_sharpness:
    """Compute posterior sharpness (normalised CI widths) for a given encoder × mode."""
    input:
        theta_estimates=f"{results_dir}/{{encoder}}/{{mode}}/theta_estimates.npy",
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        sharpness=f"{results_dir}/{{encoder}}/{{mode}}/sharpness.json",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/compute_posterior_sharpness.py \
            --theta_estimates {input.theta_estimates} \
            --truncated_bounds {input.truncated_bounds} \
            --output {output.sharpness} \
            --label {wildcards.encoder}_{wildcards.mode}
        """


rule collect_sharpness_results:
    """Aggregate sharpness results into a comparison plot."""
    input:
        sharpness=expand(f"{results_dir}/{{encoder}}/{{mode}}/sharpness.json",
                         encoder=ENCODERS, mode=MODES),
    output:
        plot=f"{results_dir}/sharpness_comparison.png",
        table=f"{results_dir}/sharpness_comparison.csv",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/collect_sharpness_results.py \
            --results_dir {results_dir} \
            --encoders {ENCODERS_STR} \
            --modes deterministic \
            --output_plot {output.plot} \
            --output_table {output.table}
        """


# ===================================================================
# Seed study: train shallow d128 ViT with 5 different seeds, sample posteriors
# ===================================================================

rule train_fm_seed_study:
    """Train flow matching with the shallow d128 ViT on a specific seed."""
    input:
        datasets=TRAIN_DATASETS,
    output:
        model=f"{results_dir}/seed_study/seed_{{seed}}/velocity_net.pt",
        params_json=f"{results_dir}/seed_study/seed_{{seed}}/interest_params.json",
    params:
        measure_dir=lambda wildcards: f"{results_dir}/seed_study/seed_{wildcards.seed}",
        n_theta=N_THETA,
        max_epochs=MAX_EPOCHS,
        schedule_epochs=MAX_SCHEDULE_EPOCHS,
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
        truncated_bounds=TRUNCATED_BOUNDS,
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
            embeddor={SEED_ENCODER} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            training.n_theta={params.n_theta} \
            training.max_epochs={params.max_epochs} \
            training.schedule_epochs={params.schedule_epochs} \
            training.stop_after_epochs=50 \
            training.sbi_lr=1e-3 \
            training.sbi_bs=256 \
            training.from_scratch=true \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +truncated_bounds={params.truncated_bounds} \
            ++seed={wildcards.seed}
        """


rule sample_posterior_seed_study:
    """Sample posterior for seed study (deterministic mode only)."""
    input:
        model=f"{results_dir}/seed_study/seed_{{seed}}/velocity_net.pt",
        datasets=TRAIN_DATASETS,
    output:
        theta_estimates=f"{results_dir}/seed_study/seed_{{seed}}/deterministic/theta_estimates.npy",
    params:
        measure_dir=lambda wildcards: f"{results_dir}/seed_study/seed_{wildcards.seed}",
        output_dir=lambda wildcards: f"{results_dir}/seed_study/seed_{wildcards.seed}/deterministic",
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
        truncated_bounds=TRUNCATED_BOUNDS,
        n_theta=N_THETA,
    wildcard_constraints:
        seed=r"\d+",
    resources:
        slurm_partition="turing",
        runtime=120,
        mem_mb=16000,
    shell:
        """
        mkdir -p {params.output_dir} && \
        ln -sf $(realpath {params.measure_dir}/best_flow_matching.pt) {params.output_dir}/best_flow_matching.pt && \
        pixi run python scripts/run_flow_matching.py \
            dataset={params.dataset_config} \
            embeddor={SEED_ENCODER} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.output_dir} \
            training.n_theta={params.n_theta} \
            training.max_epochs=1 \
            training.stop_after_epochs=1 \
            training.sbi_lr=1e-3 \
            training.sbi_bs=256 \
            training.from_scratch=false \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +mc_dropout=false \
            +sample_batch_size=2048 \
            +truncated_bounds={params.truncated_bounds}
        """


rule compute_ensemble_calibration:
    """Compute marginal + TARP calibration for the pooled seed ensemble."""
    input:
        model_checkpoints=expand(
            f"{results_dir}/seed_study/seed_{{seed}}/velocity_net.pt",
            seed=SEEDS,
        ),
        tarp_data=TARP_DATASETS,
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        marginal_calibration=f"{results_dir}/seed_study/ensemble/marginal_calibration.pdf",
        tarp_coverage=f"{results_dir}/seed_study/ensemble/tarp_coverage.pdf",
        tarp_summary=f"{results_dir}/seed_study/ensemble/tarp_summary.json",
        marginal_ranks=f"{results_dir}/seed_study/ensemble/marginal_ranks.npy",
    params:
        dataset_config=DATASET_CONFIG,
        d_omega_max=D_OMEGA_MAX,
        output_dir=f"{results_dir}/seed_study/ensemble",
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
            --embeddor {SEED_ENCODER} \
            --output_dir {params.output_dir} \
            --n_posterior_samples {params.n_posterior_samples} \
            --n_references {params.n_references} \
            --d_omega_slice {params.d_omega_max}
        """


rule sample_ensemble_posterior:
    """Sample pooled posterior from all seed models conditioned on observed data."""
    input:
        model_checkpoints=expand(
            f"{results_dir}/seed_study/seed_{{seed}}/velocity_net.pt",
            seed=SEEDS,
        ),
        datasets=TRAIN_DATASETS,
    output:
        theta_estimates=f"{results_dir}/seed_study/ensemble/theta_estimates.npy",
    params:
        dataset_config=DATASET_CONFIG,
        d_omega_max=D_OMEGA_MAX,
        output_dir=f"{results_dir}/seed_study/ensemble",
        truncated_bounds=TRUNCATED_BOUNDS,
        n_theta=N_THETA,
        checkpoint_list=lambda wildcards, input: " ".join(input.model_checkpoints),
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
    resources:
        slurm_partition="turing",
        runtime=240,
        mem_mb=16000,
    shell:
        """
        pixi run python scripts/sample_ensemble_posterior.py \
            --model_checkpoints {params.checkpoint_list} \
            --truncated_bounds {params.truncated_bounds} \
            --dataset_config {params.dataset_config} \
            --embeddor {SEED_ENCODER} \
            --datasets {params.dataset_list} \
            --output_dir {params.output_dir} \
            --n_theta {params.n_theta} \
            --d_omega_slice {params.d_omega_max}
        """


rule prepare_ensemble_predictive_thetas:
    """Rejection-sample ensemble posterior, insert sigma, subsample for simulation."""
    input:
        theta_estimates=f"{results_dir}/seed_study/ensemble/theta_estimates.npy",
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        thetas=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_log_probs.npy",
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
param_names = ['F2_dd', 'F2_dp', 'F4_dd', 'G1_dp', 'G3_dp', 'Gam_c', 'soc_c', 'soc_v_i', 'soc_v_n', 'tenDq', 'xoffset']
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
    """Forward-simulate ensemble posterior samples through EDRIXS."""
    input:
        thetas=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{results_dir}/seed_study/ensemble/posterior_predictive/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=f"{results_dir}/seed_study/ensemble/posterior_predictive",
        n_samples=N_PREDICTIVE,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation.py \
            --theta_file {params.sbi_dir}/{input.thetas} \
            --log_prob_file {params.sbi_dir}/{input.log_probs} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_samples} \
            --random_sampling \
            --current_round 0 \
        && cd {params.sbi_dir}
        """


rule compute_ensemble_predictive_l1:
    """Compute L1 distance between ensemble posterior predictive and observed data."""
    input:
        simulations=f"{results_dir}/seed_study/ensemble/posterior_predictive/simulations.h5",
        obs_file=OBS_FILE,
    output:
        l1=f"{results_dir}/seed_study/ensemble/l1_distance.json",
    params:
        d_omega_max=D_OMEGA_MAX,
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
            --d_omega_slice {params.d_omega_max} \
            --filter_sigma {params.filter_sigma} \
            --label ensemble
        """


rule plot_ensemble_predictive_slices:
    """Plot posterior predictive slices vs observed for the ensemble."""
    input:
        predictive_sims=f"{results_dir}/seed_study/ensemble/posterior_predictive/simulations.h5",
        ref_sim=ref_sim,
        datasets=TRAIN_DATASETS,
    output:
        eloss_plot=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_slices_eloss.pdf",
        omega_plot=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_slices_omega.pdf",
        eloss_samples=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_slices_eloss_samples.pdf",
        omega_samples=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_slices_omega_samples.pdf",
        mean_2d=f"{results_dir}/seed_study/ensemble/posterior_predictive/predictive_mean_2d.pdf",
    params:
        measure_dir=f"{results_dir}/seed_study",
        predictive_sim_path=f"{results_dir}/seed_study/ensemble/posterior_predictive/simulations.h5",
        dataset_list=lambda wildcards, input: ','.join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=15,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/plot_posterior_predictive_slices.py \
            dataset={params.dataset_config} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +predictive_sim_path={params.predictive_sim_path} \
            +ref_sim_path={input.ref_sim} \
            +out_subdir=ensemble/posterior_predictive \
        """


rule plot_seed_marginals:
    """Overlay marginal posteriors from all seed study runs."""
    input:
        theta_files=expand(
            f"{results_dir}/seed_study/seed_{{seed}}/deterministic/theta_estimates.npy",
            seed=SEEDS,
        ),
        param_names_json=f"{results_dir}/seed_study/seed_0/interest_params.json",
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        plot=f"{results_dir}/seed_study/seed_marginals.png",
    params:
        theta_list=lambda wildcards, input: " ".join(input.theta_files),
        labels=" ".join([f"seed_{s}" for s in SEEDS]),
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/plot_seed_marginals.py \
            --theta_files {params.theta_list} \
            --labels {params.labels} \
            --param_names_json {input.param_names_json} \
            --truncated_bounds {input.truncated_bounds} \
            --output {output.plot}
        """


# ===================================================================
# Impact analysis: G3_dp scan for narrow model (L1-best anchor)
# ===================================================================

IMPACT_ENCODER = "col_vit_bench_d128_shallow_narrow"
IMPACT_MODE = "deterministic"
IMPACT_PARAM = "G3_dp"
N_IMPACT_GRID = 100

rule generate_l1_impact_thetas:
    """Generate impact-grid thetas varying G3_dp around L1-best predictive sample."""
    input:
        l1_json=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/l1_distance.json",
        predictive_thetas=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/posterior_predictive/predictive_thetas.npy",
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        thetas=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}/impact_thetas.npy",
        log_probs=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}/impact_log_probs.npy",
        meta=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}/impact_metadata.json",
    params:
        output_dir=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}",
        n_grid=N_IMPACT_GRID,
        vary_param=IMPACT_PARAM,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/generate_l1_impact_thetas.py \
            --l1_json {input.l1_json} \
            --predictive_thetas {input.predictive_thetas} \
            --truncated_bounds {input.truncated_bounds} \
            --vary_param {params.vary_param} \
            --n_grid {params.n_grid} \
            --output_dir {params.output_dir}
        """


rule simulate_l1_impact_grid:
    """Forward-simulate the G3_dp impact grid through EDRIXS."""
    input:
        thetas=rules.generate_l1_impact_thetas.output.thetas,
        log_probs=rules.generate_l1_impact_thetas.output.log_probs,
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}",
        n_samples=N_IMPACT_GRID,
    resources:
        slurm_partition="turing",
        runtime=120,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation.py \
            --theta_file {params.sbi_dir}/{input.thetas} \
            --log_prob_file {params.sbi_dir}/{input.log_probs} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_samples} \
            --random_sampling \
            --start_index 0 \
            --current_round 0 \
        && cd {params.sbi_dir}
        """


rule plot_l1_impact_slices:
    """Plot impact slices for the G3_dp scan."""
    input:
        impact_sims=rules.simulate_l1_impact_grid.output.simulations,
        impact_meta=rules.generate_l1_impact_thetas.output.meta,
        anchor_sims=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/posterior_predictive/simulations.h5",
        l1_json=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/l1_distance.json",
        obs_file=OBS_FILE,
    output:
        impact_slices=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}/impact_slices.png",
        impact_slices_domega=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}/impact_slices_domega.png",
    params:
        output_dir=f"{results_dir}/{IMPACT_ENCODER}/{IMPACT_MODE}/impact_{IMPACT_PARAM}",
        d_omega_max=D_OMEGA_MAX,
    resources:
        slurm_partition="turing",
        runtime=10,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    run:
        import json
        with open(input.l1_json) as f:
            anchor_idx = json.load(f)["l1_best_index"]
        shell(
            "pixi run python scripts/plot_l1_impact_slices.py "
            "--impact_sims {input.impact_sims} "
            "--impact_meta {input.impact_meta} "
            "--anchor_sims {input.anchor_sims} "
            f"--anchor_index {anchor_idx} "
            "--obs_file {input.obs_file} "
            "--output_dir {params.output_dir} "
            "--d_omega_slice {params.d_omega_max}"
        )


# ===================================================================
# Ensemble architecture comparison: train 5-seed ensembles for
# multiple encoders and compare calibration quality.
# ===================================================================

rule train_fm_encoder_seed:
    """Train flow matching for a given encoder with a specific seed."""
    input:
        datasets=TRAIN_DATASETS,
    output:
        model=f"{results_dir}/ensemble_comparison/{{encoder}}/seed_{{seed}}/velocity_net.pt",
    params:
        measure_dir=lambda wc: f"{results_dir}/ensemble_comparison/{wc.encoder}/seed_{wc.seed}",
        n_theta=N_THETA,
        max_epochs=MAX_EPOCHS,
        schedule_epochs=MAX_SCHEDULE_EPOCHS,
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
        truncated_bounds=TRUNCATED_BOUNDS,
        encoder_wd=lambda wildcards: MLP_ENCODER_WEIGHT_DECAY if wildcards.encoder == "mlp_bench" else 0.01,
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
            embeddor={wildcards.encoder} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            training.n_theta={params.n_theta} \
            training.max_epochs={params.max_epochs} \
            training.schedule_epochs={params.schedule_epochs} \
            training.stop_after_epochs=50 \
            training.sbi_lr=1e-3 \
            training.sbi_bs=256 \
            training.from_scratch=true \
            training.encoder_weight_decay={params.encoder_wd} \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +mc_dropout=false \
            +sample_batch_size=2048 \
            +truncated_bounds={params.truncated_bounds} \
            ++seed={wildcards.seed}
        """


rule compute_encoder_ensemble_calibration:
    """TARP + calibration for a per-encoder ensemble (5 seeds)."""
    input:
        model_checkpoints=lambda wc: expand(
            f"{results_dir}/ensemble_comparison/{wc.encoder}/seed_{{seed}}/velocity_net.pt",
            seed=SEEDS),
        tarp_data=TARP_DATASETS,
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        tarp_coverage=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/tarp_coverage.pdf",
        tarp_summary=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/tarp_summary.json",
        marginal_calibration=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/marginal_calibration.pdf",
        marginal_ranks=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/marginal_ranks.npy",
    params:
        dataset_config=DATASET_CONFIG,
        d_omega_max=D_OMEGA_MAX,
        output_dir=lambda wc: f"{results_dir}/ensemble_comparison/{wc.encoder}/ensemble",
        checkpoint_list=lambda wc, input: " ".join(input.model_checkpoints),
        tarp_data_list=lambda wc, input: " ".join(input.tarp_data),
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
            --embeddor {wildcards.encoder} \
            --output_dir {params.output_dir} \
            --n_posterior_samples {params.n_posterior_samples} \
            --n_references {params.n_references} \
            --d_omega_slice {params.d_omega_max}
        """


rule collect_ensemble_comparison:
    """Aggregate ensemble TARP results across architectures into a comparison plot."""
    input:
        summaries=expand(f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/tarp_summary.json",
                         encoder=ENSEMBLE_ENCODERS),
    output:
        plot=f"{results_dir}/ensemble_comparison/ensemble_tarp_comparison.png",
    resources:
        slurm_partition="turing",
        runtime=5,
        mem_mb=4000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    run:
        import json
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(figsize=(8, 5))
        encoders = ENSEMBLE_ENCODERS
        deviations = []
        for encoder in encoders:
            with open(f"{results_dir}/ensemble_comparison/{encoder}/ensemble/tarp_summary.json") as f:
                summary = json.load(f)
            deviations.append(summary["area_deviation"])

        ax.bar(range(len(encoders)), deviations, alpha=0.7)
        ax.set_xticks(range(len(encoders)))
        ax.set_xticklabels(encoders, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("TARP area deviation (lower is better)")
        ax.set_title("Ensemble TARP calibration by encoder architecture")
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(output.plot, dpi=150)
        plt.close(fig)


# ===================================================================
# Ensemble posterior predictive per encoder architecture
# ===================================================================

rule sample_encoder_ensemble_posterior:
    """Sample pooled posterior from all seed models for a given encoder."""
    input:
        model_checkpoints=lambda wc: expand(
            f"{results_dir}/ensemble_comparison/{wc.encoder}/seed_{{seed}}/velocity_net.pt",
            seed=SEEDS),
        datasets=TRAIN_DATASETS,
    output:
        theta_estimates=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/theta_estimates.npy",
    params:
        dataset_config=DATASET_CONFIG,
        d_omega_max=D_OMEGA_MAX,
        output_dir=lambda wc: f"{results_dir}/ensemble_comparison/{wc.encoder}/ensemble",
        truncated_bounds=TRUNCATED_BOUNDS,
        n_theta=N_THETA,
        checkpoint_list=lambda wildcards, input: " ".join(input.model_checkpoints),
        dataset_list=lambda wildcards, input: ",".join(input.datasets),
    resources:
        slurm_partition="turing",
        runtime=240,
        mem_mb=16000,
    shell:
        """
        pixi run python scripts/sample_ensemble_posterior.py \
            --model_checkpoints {params.checkpoint_list} \
            --truncated_bounds {params.truncated_bounds} \
            --dataset_config {params.dataset_config} \
            --embeddor {wildcards.encoder} \
            --datasets {params.dataset_list} \
            --output_dir {params.output_dir} \
            --n_theta {params.n_theta} \
            --d_omega_slice {params.d_omega_max}
        """


rule prepare_encoder_ensemble_predictive_thetas:
    """Rejection-sample per-encoder ensemble posterior, insert sigma, subsample."""
    input:
        theta_estimates=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/theta_estimates.npy",
        truncated_bounds=TRUNCATED_BOUNDS,
    output:
        thetas=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_log_probs.npy",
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
param_names = ['F2_dd', 'F2_dp', 'F4_dd', 'G1_dp', 'G3_dp', 'Gam_c', 'soc_c', 'soc_v_i', 'soc_v_n', 'tenDq', 'xoffset']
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


rule simulate_encoder_ensemble_predictive:
    """Forward-simulate per-encoder ensemble posterior samples through EDRIXS."""
    input:
        thetas=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_thetas.npy",
        log_probs=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_log_probs.npy",
        edrixs_repo=rules.setup_edrixs.output,
    output:
        simulations=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/simulations.h5",
    params:
        sbi_dir=os.getcwd(),
        out_dir=lambda wc: f"{results_dir}/ensemble_comparison/{wc.encoder}/ensemble/posterior_predictive",
        n_samples=N_PREDICTIVE,
    resources:
        slurm_partition="turing",
        runtime=60,
        mem_mb=8000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        cd {input.edrixs_repo} && \
        pixi run python run_simulation.py \
            --theta_file {params.sbi_dir}/{input.thetas} \
            --log_prob_file {params.sbi_dir}/{input.log_probs} \
            --out_dir {params.sbi_dir}/{params.out_dir} \
            --n_samples {params.n_samples} \
            --random_sampling \
            --current_round 0 \
        && cd {params.sbi_dir}
        """


rule compute_encoder_ensemble_l1:
    """Compute L1 distance for per-encoder ensemble posterior predictive."""
    input:
        simulations=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/simulations.h5",
        obs_file=OBS_FILE,
    output:
        l1=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/l1_distance.json",
    params:
        d_omega_max=D_OMEGA_MAX,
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
            --d_omega_slice {params.d_omega_max} \
            --filter_sigma {params.filter_sigma} \
            --label {wildcards.encoder}_ensemble
        """


rule plot_encoder_ensemble_predictive_slices:
    """Plot posterior predictive slices vs observed for a per-encoder ensemble."""
    input:
        predictive_sims=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/simulations.h5",
        ref_sim=ref_sim,
        datasets=TRAIN_DATASETS,
    output:
        eloss_plot=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_slices_eloss.pdf",
        omega_plot=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_slices_omega.pdf",
        eloss_samples=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_slices_eloss_samples.pdf",
        omega_samples=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_slices_omega_samples.pdf",
        mean_2d=f"{results_dir}/ensemble_comparison/{{encoder}}/ensemble/posterior_predictive/predictive_mean_2d.pdf",
    params:
        measure_dir=lambda wc: f"{results_dir}/ensemble_comparison/{wc.encoder}",
        predictive_sim_path=lambda wc: f"{results_dir}/ensemble_comparison/{wc.encoder}/ensemble/posterior_predictive/simulations.h5",
        dataset_list=lambda wildcards, input: ','.join(input.datasets),
        d_omega_max=D_OMEGA_MAX,
        dataset_config=DATASET_CONFIG,
    resources:
        slurm_partition="turing",
        runtime=15,
        mem_mb=16000,
        slurm_extra="--nodes=1 --gpus-per-node=0",
    shell:
        """
        pixi run python scripts/plot_posterior_predictive_slices.py \
            dataset={params.dataset_config} \
            'dataset.data.datasets=[{params.dataset_list}]' \
            measure_dir={params.measure_dir} \
            dataset.data.norm=sum \
            dataset.data.d_omega_slice={params.d_omega_max} \
            +predictive_sim_path={params.predictive_sim_path} \
            +ref_sim_path={input.ref_sim} \
            +out_subdir=ensemble/posterior_predictive \
        """
