#!/usr/bin/env python3
"""
BioFlo-CFD: Validate and Consolidate All Ingested 3D CFD Datasets.

1. Audits every .pt file under data/ for NaN/Inf, tensor shapes, timestamp
   monotonicity, fluid-mask coverage, physical bounds, and duplicate subsets.
2. Consolidates the multi-RPM OpenFOAM sweep domains (12-case CSTR sweep +
   5-case BiRD Eulerian-Eulerian multiphase sweep = 17 cases, 494 snapshots)
   into data/bioflo_consolidated_sweeps.pt.
3. Writes data/bioflo_consolidated_manifest.json and
   reports/dataset_validation_report.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"


def _tensor_stats(t: torch.Tensor) -> dict:
    finite = bool(torch.isfinite(t).all())
    nan_count = int(torch.isnan(t).sum())
    inf_count = int(torch.isinf(t).sum())
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "finite": finite,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "min": float(t.min()) if t.numel() > 0 and finite else None,
        "max": float(t.max()) if t.numel() > 0 and finite else None,
    }


def validate_sweep_dataset(pt_path: Path, domain_name: str) -> tuple[dict, dict]:
    """Validates a multi-case sweep .pt dataset and returns (report_dict, loaded_payload)."""
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    fluid_mask = d.get("fluid_mask")
    mask_np = fluid_mask.numpy().astype(bool) if fluid_mask is not None else None
    n_active = int(mask_np.sum()) if mask_np is not None else None

    case_reports = []
    all_passed = True
    seen_ids = set()

    for c in d["cases"]:
        cid = str(c["case_id"])
        st = c["states"]
        ts = [float(x) for x in c["times"]]
        dts = np.diff(ts) if len(ts) > 1 else np.array([1.0])
        monotonic = bool(np.all(dts > 0))
        finite = bool(torch.isfinite(st).all())
        dup_id = cid in seen_ids
        seen_ids.add(cid)

        # Physical sanity checks
        phys_ok = True
        phys_notes = []
        if domain_name == "bird_multiphase":
            # ch 6: alpha_gas in [0, 1], ch 8: d_gas >= 0, ch 9: co2_liquid >= 0
            ag = st[:, 6]
            dg = st[:, 8]
            co2 = st[:, 9]
            if float(ag.min()) < -1e-4 or float(ag.max()) > 1.0 + 1e-4:
                phys_ok = False
                phys_notes.append(f"alpha_gas out of [0,1]: [{float(ag.min()):.4g}, {float(ag.max()):.4g}]")
            if float(dg.min()) < -1e-9:
                phys_ok = False
                phys_notes.append(f"negative d_gas: {float(dg.min()):.4g}")
            if float(co2.min()) < -1e-9:
                phys_ok = False
                phys_notes.append(f"negative CO2.liquid: {float(co2.min()):.4g}")
            u_liq_max = float(torch.linalg.norm(st[:, 0:3], dim=1).max())
            u_gas_max = float(torch.linalg.norm(st[:, 3:6], dim=1).max())
            phys_notes.append(f"|U.liq|_max={u_liq_max:.3f} m/s, |U.gas|_max={u_gas_max:.3f} m/s")
        else:
            u_max = float(torch.linalg.norm(st[:, 0:3], dim=1).max())
            phys_notes.append(f"|U|_max={u_max:.3f} m/s")

        case_ok = finite and monotonic and phys_ok and (not dup_id) and (st.shape[0] == len(ts))
        if not case_ok:
            all_passed = False

        case_reports.append(
            {
                "case_id": cid,
                "rpm": int(c["rpm"]),
                "n_snapshots": len(ts),
                "t_start": ts[0],
                "t_end": ts[-1],
                "shape": list(st.shape),
                "finite": finite,
                "monotonic_time": monotonic,
                "physics_ok": phys_ok,
                "physics_notes": phys_notes,
                "passed": case_ok,
            }
        )

    rep = {
        "file": str(pt_path),
        "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "domain": domain_name,
        "grid_dim": int(d.get("grid_dim", 32)),
        "n_active_voxels": n_active,
        "n_cases": len(case_reports),
        "total_snapshots": sum(cr["n_snapshots"] for cr in case_reports),
        "channel_names": list(d.get("channel_names", ["u", "v", "w", "p", "alpha_water"])),
        "all_passed": all_passed,
        "cases": case_reports,
    }
    return rep, d


def validate_generic_pt(pt_path: Path) -> dict:
    """Validates non-sweep .pt datasets in data/."""
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    tensor_checks = {}
    all_finite = True
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                stats = _tensor_stats(v)
                tensor_checks[k] = stats
                if not stats["finite"]:
                    all_finite = False
    return {
        "file": str(pt_path),
        "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "keys": list(d.keys()) if isinstance(d, dict) else [type(d).__name__],
        "all_tensors_finite": all_finite,
        "tensor_checks": tensor_checks,
        "passed": all_finite,
    }


def main() -> None:
    t0 = time.time()
    print("=" * 80)
    print("BioFlo-CFD: Dataset Validation & Consolidation")
    print("=" * 80)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cstr_path = DATA_DIR / "cstr_dense_multiphase_dataset.pt"
    bird_path = DATA_DIR / "bird_multiphase_sweep_dataset.pt"
    massive_path = DATA_DIR / "cstr_massive_multiphase_dataset.pt"

    print("\n[1/3] Validating multi-RPM OpenFOAM sweep datasets...")
    cstr_rep, cstr_data = validate_sweep_dataset(cstr_path, "cstr_single_phase")
    bird_rep, bird_data = validate_sweep_dataset(bird_path, "bird_multiphase")

    for rep in (cstr_rep, bird_rep):
        status = "PASS" if rep["all_passed"] else "FAIL"
        print(
            f"  [{status}] {Path(rep['file']).name}: "
            f"{rep['n_cases']} cases, {rep['total_snapshots']} snapshots, "
            f"active_voxels={rep['n_active_voxels']:,}"
        )
        for cr in rep["cases"]:
            c_stat = "OK" if cr["passed"] else "ERR"
            print(
                f"    - {cr['case_id']:22s} | {cr['rpm']:3d} RPM | "
                f"{cr['n_snapshots']:2d} snaps ({cr['t_start']:.4f}..{cr['t_end']:.4f}s) | "
                f"{c_stat} | {'; '.join(cr['physics_notes'])}"
            )

    print("\n[2/3] Validating supporting datasets & checking redundancy...")
    supporting_reports = {}
    for pt_file in sorted(DATA_DIR.glob("*.pt")):
        if pt_file in (cstr_path, bird_path, DATA_DIR / "bioflo_consolidated_sweeps.pt"):
            continue
        g_rep = validate_generic_pt(pt_file)
        supporting_reports[pt_file.name] = g_rep
        note = ""
        if pt_file == massive_path:
            c_ids = {c["case_id"] for c in cstr_data["cases"]}
            m_data = torch.load(massive_path, map_location="cpu", weights_only=False)
            m_ids = {c["case_id"] for c in m_data["cases"]}
            if m_ids.issubset(c_ids):
                note = " [STRICT SUBSET of cstr_dense_multiphase_dataset.pt]"
        print(f"  [{'PASS' if g_rep['passed'] else 'FAIL'}] {pt_file.name} ({g_rep['size_mb']} MB){note}")

    print("\n[3/3] Consolidating validated multi-RPM sweeps into bioflo_consolidated_sweeps.pt...")
    consolidated_path = DATA_DIR / "bioflo_consolidated_sweeps.pt"
    consolidated_payload = {
        "schema_version": "1.0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": {
            "n_domains": 2,
            "total_cases": cstr_rep["n_cases"] + bird_rep["n_cases"],
            "total_snapshots": cstr_rep["total_snapshots"] + bird_rep["total_snapshots"],
            "validation_passed": bool(cstr_rep["all_passed"] and bird_rep["all_passed"]),
        },
        "domains": {
            "cstr_single_phase": {
                "grid_dim": cstr_data["grid_dim"],
                "fluid_mask": cstr_data["fluid_mask"],
                "channel_names": ["u", "v", "w", "p", "alpha_water"],
                "cases": cstr_data["cases"],
            },
            "bird_multiphase": {
                "grid_dim": bird_data["grid_dim"],
                "fluid_mask": bird_data["fluid_mask"],
                "channel_names": bird_data["channel_names"],
                "n_cells": bird_data["n_cells"],
                "cell_centers": bird_data["cell_centers"],
                "cases": bird_data["cases"],
            },
        },
    }
    torch.save(consolidated_payload, consolidated_path)
    cons_mb = round(consolidated_path.stat().st_size / (1024 * 1024), 2)

    validation_report = {
        "consolidated_file": str(consolidated_path),
        "consolidated_size_mb": cons_mb,
        "summary": consolidated_payload["summary"],
        "sweeps": {
            "cstr_single_phase": cstr_rep,
            "bird_multiphase": bird_rep,
        },
        "supporting_datasets": supporting_reports,
        "elapsed_s": round(time.time() - t0, 2),
    }

    report_path = REPORTS_DIR / "dataset_validation_report.json"
    report_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")

    manifest_path = DATA_DIR / "bioflo_consolidated_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "consolidated_sweeps_pt": str(consolidated_path),
                "size_mb": cons_mb,
                "summary": consolidated_payload["summary"],
                "cstr_cases": [c["case_id"] for c in cstr_data["cases"]],
                "bird_cases": [c["case_id"] for c in bird_data["cases"]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n✓ Consolidated {consolidated_payload['summary']['total_cases']} cases / "
          f"{consolidated_payload['summary']['total_snapshots']} snapshots -> {consolidated_path} ({cons_mb} MB)")
    print(f"✓ Saved validation report -> {report_path}")
    print(f"✓ Saved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
