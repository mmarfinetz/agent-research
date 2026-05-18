# V0.88 Publication Plots Memo

Date: 2026-05-07

## Artifacts

- Plot script: `analysis/make_publication_plots.py`
- Generated figures: `runs/v0_88_publication_plots/figures`
- Summary JSON: `runs/v0_88_publication_plots/publication_plots_summary.json`
- Copies for arXiv source: `paper_arxiv/figures/figure_6_*.png` through `figure_10_*.png`

## Generated Figures

1. `figure_6_hardcoded_sweep_landscape.png`
   - Source: `runs/v0_83_stability_sweep_v0_82_repair034/search_history.csv`
   - Shows an oblique 3D scatter of learning rate, share-credit learning rate, and share-credit stride.
   - Color is hardcoded margin over shared.
   - Entropy coefficient is encoded by marker shape.
   - Important caveat: this sweep only has `seed0_margin`, `seed3_margin`, and `seed4_margin`; seed 1 and seed 2 panels are explicitly marked as not evaluated.

2. `figure_7_condition_cloud_3d.png`
   - Source: `runs/v0_86_perseed_ceiling_audit_seed01234/tables/main_coupling_table.csv`
   - Each point is one seed-condition run in `(C_policy, lifetime, share_rate)` space.

3. `figure_8_per_pair_jsd_heatmaps.png`
   - Source: `runs/v0_87_train_seed01234_perseed_ceiling_bootstrap/manifest.csv` and each run's `pairwise_rollouts.csv`
   - Produces 15 panels: 5 seeds by 3 conditions.
   - Each panel is the ordered 4x4 actor-partner JSD matrix, with diagonal cells omitted.

4. `figure_9_policy_action_embedding.png`
   - Source: same pairwise rollout manifest.
   - Uses the saved `pi_i_0` through `pi_i_6` action-probability vectors.
   - UMAP/t-SNE dependencies are not installed in the current runtime, so the generated figure uses deterministic PCA as a fallback.

5. `figure_10_training_trajectory_proxy.png`
   - Source: `runs/v0_45_promoted_branch_package_seed01234_v3/tables/all_training_logs.csv`
   - The requested `update x C_policy x lifetime` trajectory cannot be generated from current logs because per-update `C_policy_alive` was not saved.
   - A proxy plot was generated using `update x mean_lifetime x share_rate`.

## Recommendation

For the paper body, the strongest new candidate is `figure_6_hardcoded_sweep_landscape.png`, because it directly visualizes why the single hardcoded recipe story is brittle. `figure_7_condition_cloud_3d.png` is also useful for distinguishing the behavioral profiles of floor, shared, and ceiling. The per-pair heatmap is information-rich but probably better as a supplement unless the manuscript expands the mechanism section.
