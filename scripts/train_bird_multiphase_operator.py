#!/usr/bin/env python3
"""
BioFlo-CFD: Train BiRD Eulerian-Eulerian Multiphase Parametric Neural POD Operator.

Trains NeuralPODOperator3D across 4 BiRD multiphase RPM conditions:
  - Training RPMs: 150, 250, 450, 550 RPM
  - Held-Out Tier B: ~15% intermediate timesteps from training RPMs
  - Held-Out Tier C (Zero-Shot): 350 RPM (12 snapshots, 0 training exposure)

Predicts all 10 coupled Eulerian-Eulerian multiphase fields simultaneously:
  U.liquid (3), U.gas (3), alpha.gas (1), p_rgh (1), d.gas (1), CO2.liquid (1)

Saves:
  - models/bird_multiphase_pod_net_best.pt
  - reports/bird_multiphase_generalization_report.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from nlss.models.neural_pod_operator_3d import NeuralPODOperator3D
from nlss.validation.velocity_metrics import relative_l2_error

TRAIN_RPMS = [150, 250, 450, 550]
TEST_RPM = 350


def extract_case_dofs(case_dict: dict, mask_flat: np.ndarray, n_active: int, n_channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts masked multiphase DOFs (N_snaps, n_channels * n_active) and (t, RPM) parameters."""
    st = case_dict["states"].numpy()
    ts = np.array(case_dict["times"], dtype=np.float64)
    n_snaps = st.shape[0]
    out = np.zeros((n_snaps, n_channels * n_active), dtype=np.float32)
    for i in range(n_snaps):
        for ch in range(n_channels):
            out[i, ch * n_active : (ch + 1) * n_active] = st[i, ch].reshape(-1)[mask_flat]
    params = np.column_stack([ts, np.full(n_snaps, float(case_dict["rpm"]))]).astype(np.float32)
    return out, params, ts


def compute_channel_metrics(pred_norm: np.ndarray, true_norm: np.ndarray, scales: np.ndarray, n_active: int) -> dict:
    """Computes physical-space relative L2 / accuracy for each physical field group."""
    groups = {
        "U.liquid": (0, 3),
        "U.gas": (3, 6),
        "alpha.gas": (6, 7),
        "p_rgh": (7, 8),
        "d.gas": (8, 9),
        "CO2.liquid": (9, 10),
    }
    metrics = {}
    for name, (c0, c1) in groups.items():
        s0, s1 = c0 * n_active, c1 * n_active
        p_phys = pred_norm[:, s0:s1]
        t_phys = true_norm[:, s0:s1]
        # Unscale per channel
        for ch_offset, ch in enumerate(range(c0, c1)):
            sl = slice(ch_offset * n_active, (ch_offset + 1) * n_active)
            p_phys = p_phys.copy()
            t_phys = t_phys.copy()
            p_phys[:, sl] *= scales[ch]
            t_phys[:, sl] *= scales[ch]
        rel = float(relative_l2_error(torch.from_numpy(p_phys), torch.from_numpy(t_phys)))
        metrics[name] = {
            "rel_l2_pct": round(rel * 100.0, 2),
            "accuracy_pct": round((1.0 - rel) * 100.0, 2),
        }
    return metrics


def main() -> None:
    print("=" * 80)
    print("BioFlo-CFD: BiRD Multiphase Parametric Neural POD Training & Tier C Benchmark")
    print("=" * 80)

    data_path = BASE_DIR / "data" / "bird_multiphase_sweep_dataset.pt"
    models_dir = BASE_DIR / "models"
    reports_dir = BASE_DIR / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"• Hardware Device: {device}")

    d = torch.load(data_path, map_location="cpu", weights_only=False)
    fluid_mask = d["fluid_mask"].numpy().astype(bool)
    mask_flat = fluid_mask.reshape(-1)
    n_active = int(mask_flat.sum())
    channel_names = list(d["channel_names"])
    n_channels = len(channel_names)
    cases_by_rpm = {int(c["rpm"]): c for c in d["cases"]}
    print(f"• Active fluid cells: {n_active:,} / {mask_flat.size:,} | Channels: {n_channels} ({n_channels * n_active:,} DOFs)")

    train_x_list, train_p_list = [], []
    tier_b_x_list, tier_b_p_list = [], []
    train_rpms = []

    print("\n• Partitioning BiRD Multiphase Sweep (Zero-Shot Held-Out = 350 RPM):")
    for rpm in TRAIN_RPMS:
        c = cases_by_rpm[rpm]
        x_c, p_c, ts_c = extract_case_dofs(c, mask_flat, n_active, n_channels)
        n_snaps = len(ts_c)
        step = max(3, n_snaps // max(2, round(n_snaps * 0.15)))
        b_idx = [i for i in range(1, n_snaps - 1, step)]
        tr_idx = [i for i in range(n_snaps) if i not in b_idx]

        train_x_list.append(x_c[tr_idx])
        train_p_list.append(p_c[tr_idx])
        tier_b_x_list.append(x_c[b_idx])
        tier_b_p_list.append(p_c[b_idx])
        train_rpms.append(float(rpm))
        print(f"  - {rpm:3d} RPM: {len(tr_idx):2d} train / {len(b_idx):2d} Tier B held-out (t={ts_c[0]:.4f}..{ts_c[-1]:.4f}s)")

    x_test, p_test, ts_test = extract_case_dofs(cases_by_rpm[TEST_RPM], mask_flat, n_active, n_channels)
    print(f"  - {TEST_RPM:3d} RPM: {len(ts_test):2d} Tier C ZERO-SHOT held-out (t={ts_test[0]:.4f}..{ts_test[-1]:.4f}s)")

    # Compute per-channel normalization scale on training data only (zero data leakage)
    train_raw = np.concatenate(train_x_list, axis=0)
    scales = np.ones(n_channels, dtype=np.float32)
    for ch in range(n_channels):
        sl = slice(ch * n_active, (ch + 1) * n_active)
        std = float(np.std(train_raw[:, sl]))
        scales[ch] = max(std, 1e-8)

    def normalize(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        for ch in range(n_channels):
            sl = slice(ch * n_active, (ch + 1) * n_active)
            out[:, sl] /= scales[ch]
        return out

    train_x_norm_list = [normalize(x) for x in train_x_list]
    train_x = np.concatenate(train_x_norm_list, axis=0)
    train_p = np.concatenate(train_p_list, axis=0)
    tier_b_x = normalize(np.concatenate(tier_b_x_list, axis=0))
    tier_b_p = np.concatenate(tier_b_p_list, axis=0)
    test_x = normalize(x_test)

    # Linear parametric mean field m(x; N) = c1*N + c0 over common time window (t <= 0.065s)
    # so longer runs (e.g. 150 RPM up to 0.145s) do not bias early-time RPM mean extrapolation
    rpm_means = []
    for r, x_tr, p_tr in zip(train_rpms, train_x_norm_list, train_p_list):
        early_mask = p_tr[:, 0] <= 0.065
        m_r = np.mean(x_tr[early_mask] if np.any(early_mask) else x_tr, axis=0)
        rpm_means.append((r, m_r))
    n_vec = np.array([r for r, _ in rpm_means], dtype=np.float64)
    a_mat = np.column_stack([n_vec, np.ones(len(n_vec))])
    m_stack = np.vstack([m for _, m in rpm_means])
    poly_coeffs, _, _, _ = np.linalg.lstsq(a_mat, m_stack, rcond=None)

    fluct_list = [x_tr - m for x_tr, (_, m) in zip(train_x_norm_list, rpm_means)]
    fluct_train = np.concatenate(fluct_list, axis=0)

    n_modes = 32
    print(f"\n• Calibrating Multiphase Fluctuation POD Basis ({n_modes} modes on {fluct_train.shape[0]} snapshots)...")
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
    model.set_parameter_bounds([0.0, 100.0], [0.20, 650.0])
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

    rpm_counts = np.array([len(x_tr) for x_tr in train_x_norm_list], dtype=np.float32)
    sample_weights_np = np.concatenate(
        [np.full(len(x_tr), 1.0 / cnt, dtype=np.float32) for x_tr, cnt in zip(train_x_norm_list, rpm_counts)]
    )
    sample_weights_np /= sample_weights_np.mean()
    sample_weights = torch.from_numpy(sample_weights_np).unsqueeze(1).to(device)

    print(f"\n• Training Multiphase Neural Parameter Stepper for {epochs} epochs...")
    model.train()
    t0_train = time.time()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred_a = model.predict_coefficients(p_tensor)
        loss = torch.mean(sample_weights * s_weights * (pred_a - y_tensor) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch in (1, 500, 1000, 1500, 2000, 2500):
            print(f"  Epoch [{epoch:4d}/{epochs}] Weighted Loss = {loss.item():.4f}")

    train_time = time.time() - t0_train
    model.eval()

    with torch.no_grad():
        # Tier A: POD Basis Projection Upper Bound on Held-Out 350 RPM
        m_350 = (TEST_RPM * poly_coeffs[0] + poly_coeffs[1])[None, :].astype(np.float32)
        fluct_350 = test_x - m_350
        tier_a_pred = m_350 + (fluct_350 @ retained_basis.T) @ retained_basis
        tier_a_rel = float(relative_l2_error(torch.from_numpy(tier_a_pred), torch.from_numpy(test_x)))

        # Tier B: Held-Out Intermediate Timesteps
        tier_b_pred = model(torch.from_numpy(tier_b_p).float().to(device)).cpu().numpy()
        tier_b_rel = float(relative_l2_error(torch.from_numpy(tier_b_pred), torch.from_numpy(tier_b_x)))

        # Tier C: Zero-Shot Unseen 350 RPM
        t0_inf = time.time()
        tier_c_pred = model(torch.from_numpy(p_test).float().to(device)).cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_ms = ((time.time() - t0_inf) / len(p_test)) * 1000.0
        tier_c_rel = float(relative_l2_error(torch.from_numpy(tier_c_pred), torch.from_numpy(test_x)))

    tier_c_fields = compute_channel_metrics(tier_c_pred, test_x, scales, n_active)
    tier_b_fields = compute_channel_metrics(tier_b_pred, tier_b_x, scales, n_active)

    ckpt_path = models_dir / "bird_multiphase_pod_net_best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "channel_names": channel_names,
            "channel_scales": torch.from_numpy(scales),
            "fluid_mask": d["fluid_mask"],
            "train_rpms": TRAIN_RPMS,
            "test_rpm": TEST_RPM,
        },
        ckpt_path,
    )

    report = {
        "dataset": str(data_path),
        "train_rpms": TRAIN_RPMS,
        "held_out_zero_shot_rpm": TEST_RPM,
        "n_active_voxels": n_active,
        "n_channels": n_channels,
        "channel_names": channel_names,
        "n_modes": k_modes,
        "pod_energy_captured_pct": round(float(cum_e[k_modes - 1] * 100.0), 2),
        "train_time_s": round(train_time, 2),
        "inference_ms_per_snapshot": round(inf_ms, 3),
        "tier_a_accuracy_pct": round((1.0 - tier_a_rel) * 100.0, 2),
        "tier_b_accuracy_pct": round((1.0 - tier_b_rel) * 100.0, 2),
        "tier_c_accuracy_pct": round((1.0 - tier_c_rel) * 100.0, 2),
        "tier_b_per_field": tier_b_fields,
        "tier_c_per_field": tier_c_fields,
    }
    report_path = reports_dir / "bird_multiphase_generalization_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print("BiRD MULTIPHASE GENERALIZATION RESULTS (10-Channel Eulerian-Eulerian)")
    print("=" * 80)
    print(f"• Train Time: {train_time:.2f}s | Inference Latency: {inf_ms:.3f} ms/snapshot")
    print(f"• Tier A (POD Basis Bound on 350 RPM):  {report['tier_a_accuracy_pct']:.2f}%")
    print(f"• Tier B (Held-Out Timesteps):          {report['tier_b_accuracy_pct']:.2f}%")
    print(f"• Tier C (Zero-Shot Unseen 350 RPM):    {report['tier_c_accuracy_pct']:.2f}%")
    print("\n• Tier C Zero-Shot Per-Field Accuracy (350 RPM):")
    for fname, m in tier_c_fields.items():
        print(f"  - {fname:11s}: {m['accuracy_pct']:.2f}% (Rel L2 = {m['rel_l2_pct']:.2f}%)")
    print(f"\n✓ Saved model to {ckpt_path}")
    print(f"✓ Saved report to {report_path}")


if __name__ == "__main__":
    main()
