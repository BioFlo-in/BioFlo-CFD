#!/usr/bin/env python3
"""
BioFlo-CFD: Train Dense Multi-RPM Parametric Neural POD Operator & Benchmark Tier C.

Trains NeuralPODOperator3D across 9 CSTR RPM conditions:
  - Training RPMs: 120, 200, 250, 300, 350, 400, 500, 550, 600 RPM
  - Held-Out Tier B: ~15% intermediate timesteps from training RPMs
  - Held-Out Tier C (Zero-Shot): 450 RPM (11 snapshots, 0 training exposure)

Saves:
  - models/dense_tier_c_cstr_pod_net_best.pt
  - reports/tier_c_dense_generalization_report.json
  - reports/tier_c_dense_generalization_report.html
"""

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from nlss.benchmark.openfoam_benchmark import OpenFOAMBenchmarkRunner
from nlss.models.neural_pod_operator_3d import NeuralPODOperator3D
from nlss.validation.velocity_metrics import relative_l2_error

TRAIN_CASE_IDS = [
    "case_1_120rpm",
    "dense_200rpm",
    "dense_250rpm",
    "baseline_300rpm_1_5s",
    "dense_350rpm",
    "dense_400rpm",
    "dense_500rpm",
    "dense_550rpm",
    "case_3_600rpm",
]
TEST_CASE_ID = "case_2_450rpm"


def extract_transient_window(
    case_dict: dict,
    mask_flat: np.ndarray,
    n_active: int,
    t0: float = 3.90,
    max_tau: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts aligned transient velocity DOFs and (tau, RPM) parameters."""
    st = case_dict["states"]
    ts = np.array(case_dict["times"], dtype=np.float64)
    tau = ts - t0
    idx = (tau >= -1e-5) & (tau <= max_tau + 1e-5)
    st_sub = st[idx]
    n_snaps = st_sub.shape[0]
    out = np.zeros((n_snaps, 3 * n_active), dtype=np.float32)
    for i in range(n_snaps):
        for ch in range(3):
            out[i, ch * n_active : (ch + 1) * n_active] = st_sub[i, ch].numpy().reshape(-1)[mask_flat]
    params = np.column_stack([tau[idx], np.full(n_snaps, float(case_dict["rpm"]))]).astype(np.float32)
    return out, params, tau[idx]


def main() -> None:
    print("=" * 80)
    print("BioFlo-CFD: Dense Multi-RPM Parametric Neural POD Training & Tier C Benchmark")
    print("=" * 80)

    data_path = BASE_DIR / "data" / "cstr_dense_multiphase_dataset.pt"
    models_dir = BASE_DIR / "models"
    reports_dir = BASE_DIR / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path("/home/ajit/.gemini/antigravity/brain/2a56aadc-c404-4828-a476-c7f419137646")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"• Hardware Device: {device}")

    d = torch.load(data_path, map_location="cpu", weights_only=False)
    fluid_mask = d["fluid_mask"].numpy().astype(bool)
    mask_flat = fluid_mask.reshape(-1)
    n_active = int(mask_flat.sum())
    grid_dim = int(d["grid_dim"])
    cases_by_id = {c["case_id"]: c for c in d["cases"]}
    print(f"• Active fluid cells: {n_active:,} / {mask_flat.size:,} ({3 * n_active:,} velocity DOFs)")

    train_x_list, train_p_list = [], []
    tier_b_x_list, tier_b_p_list = [], []
    rpm_means = []
    train_rpms = []

    print("\n• Partitioning Aligned Transient Window (tau in [0.00, 0.50]s):")
    for cid in TRAIN_CASE_IDS:
        c = cases_by_id[cid]
        x_c, p_c, tau_c = extract_transient_window(c, mask_flat, n_active)
        n_snaps = len(tau_c)
        # Hold out ~15% interior snapshots for Tier B evaluation
        step = max(4, n_snaps // max(2, round(n_snaps * 0.15)))
        b_idx = [i for i in range(2, n_snaps - 1, step)]
        tr_idx = [i for i in range(n_snaps) if i not in b_idx]

        train_x_list.append(x_c[tr_idx])
        train_p_list.append(p_c[tr_idx])
        tier_b_x_list.append(x_c[b_idx])
        tier_b_p_list.append(p_c[b_idx])

        rpm_means.append((float(c["rpm"]), np.mean(x_c[tr_idx], axis=0)))
        train_rpms.append(float(c["rpm"]))
        print(f"  - {c['rpm']:3d} RPM ({cid}): {len(tr_idx):2d} train / {len(b_idx):2d} Tier B held-out")

    x_450, p_450, tau_450 = extract_transient_window(cases_by_id[TEST_CASE_ID], mask_flat, n_active)
    print(f"  - 450 RPM ({TEST_CASE_ID}): {len(tau_450):2d} Tier C ZERO-SHOT held-out snapshots")

    train_x = np.concatenate(train_x_list, axis=0)
    train_p = np.concatenate(train_p_list, axis=0)
    tier_b_x = np.concatenate(tier_b_x_list, axis=0)
    tier_b_p = np.concatenate(tier_b_p_list, axis=0)

    # Linear parametric mean field m(x; N) = c1*N + c0 across all 9 training RPMs
    n_vec = np.array([r for r, _ in rpm_means], dtype=np.float64)
    a_mat = np.column_stack([n_vec, np.ones(len(n_vec))])
    m_stack = np.vstack([m for _, m in rpm_means])
    poly_coeffs, _, _, _ = np.linalg.lstsq(a_mat, m_stack, rcond=None)

    fluct_list = [x_tr - m for x_tr, (_, m) in zip(train_x_list, rpm_means)]
    fluct_train = np.concatenate(fluct_list, axis=0)

    n_modes = 32
    print(f"\n• Calibrating Condition-Decoupled Fluctuation Basis ({n_modes} modes on {fluct_train.shape[0]} snapshots)...")
    _, s_vals, vt = np.linalg.svd(fluct_train, full_matrices=False)
    k_modes = min(n_modes, len(s_vals))
    retained_basis = vt[:k_modes]
    cum_e = np.cumsum(s_vals**2) / np.sum(s_vals**2)
    print(f"  ✓ Top-{k_modes} modes capture {cum_e[k_modes - 1] * 100:.2f}% of fluctuation energy")

    model = NeuralPODOperator3D(
        n_modes=k_modes,
        param_dim=2,
        hidden_dim=192,
        num_layers=4,
        num_frequencies=2,
        max_freq_log2=1.0,
    )
    model.register_buffer("mean_field", torch.from_numpy(np.mean(train_x, axis=0)).float())
    model.register_buffer("basis_matrix", torch.from_numpy(retained_basis).float())
    model.register_buffer("singular_values", torch.from_numpy(s_vals[:k_modes]).float())
    model.set_parameter_bounds([0.0, 100.0], [0.55, 700.0])
    model.set_parametric_mean_polynomial(poly_coeffs)
    model.set_training_parameters(train_p, strict=False)
    model.is_calibrated = True

    model = model.to(device)
    epochs = 2500
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    target_a = fluct_train @ retained_basis.T
    p_tensor = torch.from_numpy(train_p).float().to(device)
    y_tensor = torch.from_numpy(target_a).float().to(device)

    s_weights = model.singular_values / (torch.sum(model.singular_values) + 1e-12)
    s_weights = (s_weights / s_weights.mean()).unsqueeze(0)

    # Balance loss across RPM conditions so dense 42-snap runs don't drown 9-snap runs
    rpm_counts = np.array([len(x_tr) for x_tr in train_x_list], dtype=np.float32)
    sample_weights_np = np.concatenate(
        [np.full(len(x_tr), 1.0 / cnt, dtype=np.float32) for x_tr, cnt in zip(train_x_list, rpm_counts)]
    )
    sample_weights_np /= sample_weights_np.mean()
    sample_weights = torch.from_numpy(sample_weights_np).unsqueeze(1).to(device)

    print(f"\n• Training Neural Parameter Stepper f_theta(tau, RPM) for {epochs} epochs...")
    model.train()
    t0_train = time.time()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred_a = model.predict_coefficients(p_tensor)
        loss = torch.mean(sample_weights * s_weights * (pred_a - y_tensor) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 500 == 0 or epoch == epochs:
            rel_a = relative_l2_error(pred_a.detach().cpu().numpy(), target_a)
            print(f"  Epoch {epoch:4d}/{epochs}: Loss = {loss.item():.6e}, Mode Rel L2 = {rel_a * 100:.2f}%")

    print(f"  ✓ Training completed in {time.time() - t0_train:.2f}s")
    model.eval()

    ckpt_path = models_dir / "dense_tier_c_cstr_pod_net_best.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "n_modes": k_modes,
        "param_dim": 2,
        "hidden_dim": 192,
        "num_layers": 4,
        "num_frequencies": 4,
        "max_freq_log2": 2.0,
        "train_rpms": train_rpms,
        "held_out_rpm": 450.0,
        "grid_dim": grid_dim,
        "n_active_cells": n_active,
    }, ckpt_path)
    print(f"✓ Saved checkpoint: {ckpt_path}")

    bounds = d["grid_bounds"]
    dx = float(bounds["x"][1] - bounds["x"][0]) / grid_dim
    dy = float(bounds["y"][1] - bounds["y"][0]) / grid_dim
    dz = float(bounds["z"][1] - bounds["z"][0]) / grid_dim

    runner = OpenFOAMBenchmarkRunner(
        model=model,
        grid_shape=(grid_dim, grid_dim, grid_dim),
        spacings=(dx, dy, dz),
        fluid_mask=fluid_mask,
        tank_radius=0.25,
        impeller_radius=0.083,
        impeller_elevation=0.35,
        liquid_height=1.00,
    )

    report_data = runner.run_benchmark(
        test_snapshots=x_450,
        test_parameters=p_450,
        is_unseen_condition=True,
        operating_condition_label="Tier C Unseen Operating Condition: 450 RPM (9-RPM Dense Sweep Training)",
        tier_b_snapshots=tier_b_x,
        tier_b_parameters=tier_b_p,
    )

    json_path, html_path = runner.export_reports(
        report_data,
        output_dir=reports_dir,
        json_filename="tier_c_dense_generalization_report.json",
        html_filename="tier_c_dense_generalization_report.html",
    )
    print(f"✓ Saved JSON Report: {json_path}")
    print(f"✓ Saved HTML Report: {html_path}")

    if artifact_dir.exists():
        shutil.copy2(json_path, artifact_dir / "tier_c_dense_generalization_report.json")
        shutil.copy2(html_path, artifact_dir / "tier_c_dense_generalization_report.html")

    tier = report_data["three_tier_hierarchy"]
    rois = report_data["regional_roi_metrics"]
    glob = report_data["global_velocity_metrics"]
    inf = report_data["inference_performance"]

    print("\n" + "=" * 80)
    print("📊 DENSE 9-RPM TIER C GENERALIZATION SUMMARY (UNSEEN 450 RPM)")
    print("=" * 80)
    print(f"• Tier A (POD Basis Bound):       {tier['tier_a_pod_reconstruction']['reconstruction_accuracy_pct']:.2f}% (R² = {tier['tier_a_pod_reconstruction']['r2_score']:.6f})")
    print(f"• Tier B (In-Domain Held-Out):    {tier['tier_b_neural_prediction']['prediction_accuracy_pct']:.2f}% (Rel L2 = {tier['tier_b_neural_prediction']['rel_l2_error']*100:.2f}%)")
    print(f"• TIER C (ZERO-SHOT 450 RPM):     {tier['tier_c_cfd_generalization']['generalization_accuracy_pct']:.2f}% (Rel L2 = {tier['tier_c_cfd_generalization']['rel_l2_error']*100:.2f}%, R² = {tier['tier_c_cfd_generalization']['r2_score']:.6f})")
    print(f"• 3D Vector Alignment:            {glob['angular_alignment']['mean_angle_deg']:.2f}° (cos θ = {glob['angular_alignment']['mean_cos_theta']:.4f})")
    print(f"• Regional Impeller Zone Error:   {rois['impeller_discharge']['rel_l2_error']*100:.2f}%")
    print(f"• Regional Wall Baffles Error:    {rois['wall_baffles']['rel_l2_error']*100:.2f}%")
    print(f"• Single-Snapshot Latency:        {inf['single_snapshot_latency_ms']:.2f} ms ({inf['cfd_speedup_factor']:,.0f}× faster than OpenFOAM)")
    print("=" * 80)


if __name__ == "__main__":
    main()
