#!/usr/bin/env python3
"""
Ingest the 6 dense multi-RPM OpenFOAM CSTR sweep tarballs (200, 250, 350, 400,
500, 550 RPM) into data/cstr_dense_multiphase_dataset.pt, combining them with the
existing cases in data/cstr_massive_multiphase_dataset.pt.
"""

import math
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from nlss.io.foam_reader import parse_internal_field, read_foam_field_file
from scripts.ingest_all_cloud_and_local_runs import GRID_DIM, N_CELLS

DATA_DIR = BASE_DIR / "data"
DOWNLOADS_DIR = BASE_DIR / "outputs" / "kaggle" / "downloads"

DENSE_RPMS = [200, 250, 350, 400, 500, 550]


def build_grid_indices() -> np.ndarray:
    """Builds the 32^3 nearest-cell cKDTree index for the 894,950-cell CSTR mesh."""
    c_file = BASE_DIR / "openfoam_cases" / "professional_cstr_3d_gpu_mrf" / "1.95" / "C"
    if not c_file.exists():
        c_file = BASE_DIR / "openfoam_cases" / "professional_cstr_3d" / "0.5" / "C"
    if not c_file.exists():
        raise FileNotFoundError(f"Mesh cell coordinates file not found at {c_file}")

    c_field = read_foam_field_file(c_file)
    cell_coords = c_field.internal_field
    x_min, y_min, z_min = cell_coords.min(axis=0)
    x_max, y_max, z_max = cell_coords.max(axis=0)

    gx = np.linspace(x_min, x_max, GRID_DIM, dtype=np.float32)
    gy = np.linspace(y_min, y_max, GRID_DIM, dtype=np.float32)
    gz = np.linspace(z_min, z_max, GRID_DIM, dtype=np.float32)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=-1)

    tree = cKDTree(cell_coords)
    _, grid_indices = tree.query(grid_pts, k=1)
    return grid_indices


def _parse_field_text_fast(text: str, is_vector: bool) -> np.ndarray:
    """Fast OpenFOAM internalField parser with safe uniform/nonuniform dispatch."""
    if_pos = text.find("internalField")
    if if_pos == -1:
        return np.zeros((N_CELLS, 3) if is_vector else (N_CELLS,), dtype=np.float32)

    bf_pos = text.find("boundaryField", if_pos)
    chunk = text[if_pos:bf_pos] if bf_pos != -1 else text[if_pos:]

    if "nonuniform" in chunk:
        start = chunk.find("(")
        end = chunk.rfind(")")
        if start != -1 and end != -1:
            raw_body = chunk[start + 1 : end]
            if is_vector:
                raw_body = raw_body.replace("(", " ").replace(")", " ")
                arr = np.fromstring(raw_body, sep=" ", dtype=np.float32)
                if arr.size == N_CELLS * 3:
                    return arr.reshape(N_CELLS, 3)
            else:
                arr = np.fromstring(raw_body, sep=" ", dtype=np.float32)
                if arr.size == N_CELLS:
                    return arr
        # Fallback to regex parser if fromstring size didn't match
        return parse_internal_field(text, "volVectorField" if is_vector else "volScalarField")

    return parse_internal_field(text, "volVectorField" if is_vector else "volScalarField")


def ingest_dense_tar_streaming(tar_path: Path, grid_indices: np.ndarray) -> tuple[torch.Tensor, list[float]]:
    """Streams a dense OpenFOAM .tar.gz archive in one sequential pass."""
    raw_by_time: dict[str, dict[str, np.ndarray]] = {}

    with tarfile.open(tar_path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = [p for p in member.name.split("/") if p and p != "."]
            if len(parts) != 2:
                continue
            t_str, fname = parts
            if fname not in ("U", "p", "p_rgh", "alpha.water"):
                continue
            try:
                float(t_str)
            except ValueError:
                continue

            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            text = fobj.read().decode("utf-8", errors="ignore")
            is_vec = fname == "U"
            arr = _parse_field_text_fast(text, is_vector=is_vec)
            if arr.shape[0] == 1:
                arr = np.repeat(arr, N_CELLS, axis=0)
            if arr.shape[0] != N_CELLS:
                print(f"    [WARN] Skipping {t_str}/{fname}: got shape {arr.shape}", flush=True)
                continue
            raw_by_time.setdefault(t_str, {})[fname] = arr[grid_indices]

    sorted_times = sorted(raw_by_time.keys(), key=lambda s: float(s))
    states = []
    times = []
    for t_str in sorted_times:
        fields = raw_by_time[t_str]
        if "U" not in fields or "alpha.water" not in fields:
            continue
        p_key = "p" if "p" in fields else ("p_rgh" if "p_rgh" in fields else None)
        if p_key is None:
            continue

        u_g = fields["U"].reshape(GRID_DIM, GRID_DIM, GRID_DIM, 3)
        p_g = fields[p_key].reshape(GRID_DIM, GRID_DIM, GRID_DIM, 1)
        a_g = fields["alpha.water"].reshape(GRID_DIM, GRID_DIM, GRID_DIM, 1)
        comb = np.concatenate([u_g, p_g, a_g], axis=-1)  # (D, H, W, 5)
        states.append(np.transpose(comb, (3, 0, 1, 2)))
        times.append(float(t_str))

    return torch.from_numpy(np.stack(states, axis=0)).float(), times


def main() -> None:
    base_path = DATA_DIR / "cstr_massive_multiphase_dataset.pt"
    out_path = DATA_DIR / "cstr_dense_multiphase_dataset.pt"

    print("=" * 80)
    print("BioFlo-CFD: Dense Multi-RPM CSTR Sweep Ingestion")
    print("=" * 80)

    base_data = torch.load(base_path, map_location="cpu", weights_only=False)
    cases = list(base_data["cases"])
    existing_ids = {c["case_id"] for c in cases}

    print(f"Loaded {len(cases)} base cases from {base_path}")
    t0 = time.time()
    grid_indices = build_grid_indices()
    print(f"Built 32^3 cKDTree index in {time.time() - t0:.2f}s")

    for rpm in DENSE_RPMS:
        case_id = f"dense_{rpm}rpm"
        if case_id in existing_ids:
            print(f"  - {case_id} already present, skipping")
            continue

        tar_path = DOWNLOADS_DIR / f"bioflo-cstr-dense-sweep-{rpm}-rpm" / f"bioflo-cstr-dense-{rpm}-rpm.tar.gz"
        if not tar_path.exists():
            raise FileNotFoundError(f"Missing dense CSTR tarball: {tar_path}")

        t_start = time.time()
        print(f"  -> Streaming {tar_path.name} ({tar_path.stat().st_size / (1024**3):.2f} GB)...", flush=True)
        states_t, times = ingest_dense_tar_streaming(tar_path, grid_indices)
        omega = -2.0 * math.pi * (rpm / 60.0)
        cases.append({
            "case_id": case_id,
            "name": f"Dense Sweep: {rpm} RPM",
            "rpm": rpm,
            "omega": round(omega, 3),
            "nu": 1e-6,
            "states": states_t,
            "times": times,
        })
        print(
            f"     Ingested {states_t.shape[0]} snapshots (t={times[0]:.2f}..{times[-1]:.2f}s) "
            f"in {time.time() - t_start:.1f}s",
            flush=True,
        )

    total_snapshots = sum(int(c["states"].shape[0]) for c in cases)
    base_data["dataset_name"] = "BioFlo-CSTR-Dense-MultiRPM-CFD"
    base_data["cases"] = cases
    base_data["total_snapshots"] = total_snapshots

    torch.save(base_data, out_path)
    print("=" * 80)
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024**2):.1f} MB)")
    print(f"Total cases: {len(cases)}, Total snapshots: {total_snapshots}")
    print("=" * 80)


if __name__ == "__main__":
    main()
