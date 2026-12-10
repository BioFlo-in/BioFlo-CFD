#!/usr/bin/env python3
"""
Ingest the 5 BiRD Eulerian-Eulerian multiphase OpenFOAM tarballs
(150, 250, 350, 450, 550 RPM) into data/bird_multiphase_sweep_dataset.pt.

Channels (10 total):
  0-2: U.liquid (u_liq_x, u_liq_y, u_liq_z) [m/s]
  3-5: U.gas    (u_gas_x, u_gas_y, u_gas_z) [m/s]
  6:   alpha.gas (gas holdup) [-]
  7:   p_rgh     (dynamic pressure) [Pa]
  8:   d.gas     (Sauter mean bubble diameter) [m]
  9:   CO2.liquid (dissolved CO2 mass fraction) [-]
"""

import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from nlss.io.foam_reader import parse_internal_field

DATA_DIR = BASE_DIR / "data"
DOWNLOADS_DIR = BASE_DIR / "outputs" / "kaggle" / "downloads"

BIRD_RPMS = [150, 250, 350, 450, 550]
GRID_DIM = 32
N_CELLS = 57792
CHANNEL_NAMES = [
    "u_liq_x",
    "u_liq_y",
    "u_liq_z",
    "u_gas_x",
    "u_gas_y",
    "u_gas_z",
    "alpha_gas",
    "p_rgh",
    "d_gas",
    "co2_liquid",
]
TARGET_FILES = ("U.liquid", "U.gas", "alpha.gas", "p_rgh", "d.gas", "CO2.liquid")


def _parse_int_list(text: str) -> np.ndarray:
    start = text.find("(")
    end = text.rfind(")")
    if start == -1 or end == -1:
        return np.array([], dtype=np.int64)
    return np.fromstring(text[start + 1 : end], sep=" ", dtype=np.int64)


def compute_bird_cell_centers_from_tar(tar_path: Path) -> np.ndarray:
    """Extracts constant/polyMesh/{points,faces,owner,neighbour} and computes cell centroids."""
    mesh_texts: dict[str, str] = {}
    targets = {
        "constant/polyMesh/points",
        "constant/polyMesh/faces",
        "constant/polyMesh/owner",
        "constant/polyMesh/neighbour",
    }
    with tarfile.open(tar_path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            norm = member.name.lstrip("./")
            if norm in targets:
                fobj = tar.extractfile(member)
                if fobj is not None:
                    mesh_texts[norm.split("/")[-1]] = fobj.read().decode("utf-8", errors="ignore")
                if len(mesh_texts) == 4:
                    break

    if len(mesh_texts) != 4:
        raise RuntimeError(f"Missing polyMesh files in {tar_path}: found {list(mesh_texts.keys())}")

    # Parse points: N ( (x y z) ... )
    pts_txt = mesh_texts["points"]
    p_start = pts_txt.find("(", pts_txt.find("\n("))
    p_end = pts_txt.rfind(")")
    pts_body = pts_txt[p_start + 1 : p_end].replace("(", " ").replace(")", " ")
    points = np.fromstring(pts_body, sep=" ", dtype=np.float32).reshape(-1, 3)

    owner = _parse_int_list(mesh_texts["owner"])
    neighbour = _parse_int_list(mesh_texts["neighbour"])
    n_cells = int(max(owner.max(), neighbour.max()) + 1)

    # Parse faces: 4(v0 v1 v2 v3) or 3(v0 v1 v2)
    faces_txt = mesh_texts["faces"]
    f_start = faces_txt.find("(", faces_txt.find("\n("))
    f_end = faces_txt.rfind(")")
    face_lines = faces_txt[f_start + 1 : f_end].splitlines()

    centers = np.zeros((n_cells, 3), dtype=np.float64)
    counts = np.zeros((n_cells, 1), dtype=np.float64)
    n_internal = len(neighbour)

    f_idx = 0
    for line in face_lines:
        line = line.strip()
        if not line or "(" not in line:
            continue
        lp = line.find("(")
        rp = line.rfind(")")
        vids = np.fromstring(line[lp + 1 : rp], sep=" ", dtype=np.int64)
        fc = points[vids].mean(axis=0)
        own = owner[f_idx]
        centers[own] += fc
        counts[own] += 1.0
        if f_idx < n_internal:
            nbr = neighbour[f_idx]
            centers[nbr] += fc
            counts[nbr] += 1.0
        f_idx += 1

    counts[counts == 0] = 1.0
    return (centers / counts).astype(np.float32)


def build_grid_mapping(cell_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Builds 32^3 nearest-cell cKDTree indices and cylindrical vessel fluid_mask."""
    x_min, y_min, z_min = cell_coords.min(axis=0)
    x_max, y_max, z_max = cell_coords.max(axis=0)

    gx = np.linspace(x_min, x_max, GRID_DIM, dtype=np.float32)
    gy = np.linspace(y_min, y_max, GRID_DIM, dtype=np.float32)
    gz = np.linspace(z_min, z_max, GRID_DIM, dtype=np.float32)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=-1)

    tree = cKDTree(cell_coords)
    dists, grid_indices = tree.query(grid_pts, k=1)

    dx = (x_max - x_min) / max(1, GRID_DIM - 1)
    dy = (y_max - y_min) / max(1, GRID_DIM - 1)
    dz = (z_max - z_min) / max(1, GRID_DIM - 1)
    voxel_diag = float(np.sqrt(dx * dx + dy * dy + dz * dz))
    fluid_mask = (dists <= 1.15 * voxel_diag).reshape(GRID_DIM, GRID_DIM, GRID_DIM)

    return grid_indices, fluid_mask


def _parse_field_text_fast(text: str, is_vector: bool, n_cells: int) -> np.ndarray:
    """Fast OpenFOAM internalField parser with safe uniform/nonuniform dispatch."""
    if_pos = text.find("internalField")
    if if_pos == -1:
        return np.zeros((n_cells, 3) if is_vector else (n_cells,), dtype=np.float32)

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
                if arr.size == n_cells * 3:
                    return arr.reshape(n_cells, 3)
            else:
                arr = np.fromstring(raw_body, sep=" ", dtype=np.float32)
                if arr.size == n_cells:
                    return arr
        return parse_internal_field(text, "volVectorField" if is_vector else "volScalarField")

    return parse_internal_field(text, "volVectorField" if is_vector else "volScalarField")


def ingest_bird_tar_streaming(
    tar_path: Path, grid_indices: np.ndarray, n_cells: int
) -> tuple[torch.Tensor, list[float]]:
    """Streams a BiRD OpenFOAM .tar.gz archive in one sequential pass."""
    raw_by_time: dict[str, dict[str, np.ndarray]] = {}

    with tarfile.open(tar_path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = [p for p in member.name.split("/") if p and p != "."]
            if len(parts) != 2:
                continue
            t_str, fname = parts
            if fname not in TARGET_FILES:
                continue
            try:
                float(t_str)
            except ValueError:
                continue

            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            text = fobj.read().decode("utf-8", errors="ignore")
            is_vec = fname in ("U.liquid", "U.gas")
            arr = _parse_field_text_fast(text, is_vector=is_vec, n_cells=n_cells)
            if arr.shape[0] == 1:
                arr = np.repeat(arr, n_cells, axis=0)
            if arr.shape[0] != n_cells:
                print(f"    [WARN] Skipping {t_str}/{fname}: got shape {arr.shape}", flush=True)
                continue
            raw_by_time.setdefault(t_str, {})[fname] = arr[grid_indices]

    sorted_times = sorted(raw_by_time.keys(), key=lambda s: float(s))
    states = []
    times = []
    for t_str in sorted_times:
        fields = raw_by_time[t_str]
        if "U.liquid" not in fields or "U.gas" not in fields or "alpha.gas" not in fields:
            continue

        u_liq = fields["U.liquid"].T.reshape(3, GRID_DIM, GRID_DIM, GRID_DIM)
        u_gas = fields["U.gas"].T.reshape(3, GRID_DIM, GRID_DIM, GRID_DIM)
        alpha_gas = fields["alpha.gas"].reshape(1, GRID_DIM, GRID_DIM, GRID_DIM)
        p_rgh = fields.get(
            "p_rgh", np.zeros(GRID_DIM**3, dtype=np.float32)
        ).reshape(1, GRID_DIM, GRID_DIM, GRID_DIM)
        d_gas = fields.get(
            "d.gas", np.zeros(GRID_DIM**3, dtype=np.float32)
        ).reshape(1, GRID_DIM, GRID_DIM, GRID_DIM)
        co2_liq = fields.get(
            "CO2.liquid", np.zeros(GRID_DIM**3, dtype=np.float32)
        ).reshape(1, GRID_DIM, GRID_DIM, GRID_DIM)

        state = np.concatenate([u_liq, u_gas, alpha_gas, p_rgh, d_gas, co2_liq], axis=0)
        states.append(torch.from_numpy(state.astype(np.float32)))
        times.append(float(t_str))

    return torch.stack(states, dim=0), times


def main() -> None:
    print("=" * 80)
    print("BioFlo-CFD: Ingest BiRD Multiphase Sweep (150–550 RPM)")
    print("=" * 80)
    t_start = time.time()

    ref_tar = DOWNLOADS_DIR / "bioflo-bird-multiphase-150-rpm" / "bioflo-bird-multiphase-150-rpm.tar.gz"
    print(f"• Computing BiRD cell centroids from {ref_tar.name}...")
    cell_coords = compute_bird_cell_centers_from_tar(ref_tar)
    n_cells = cell_coords.shape[0]
    print(f"  ✓ Computed {n_cells:,} cell centroids; bounds: min={cell_coords.min(axis=0)}, max={cell_coords.max(axis=0)}")

    grid_indices, fluid_mask = build_grid_mapping(cell_coords)
    print(f"  ✓ Built {GRID_DIM}^3 grid mapping: {int(fluid_mask.sum()):,} / {GRID_DIM**3:,} active fluid voxels")

    cases = []
    for rpm in BIRD_RPMS:
        tar_path = DOWNLOADS_DIR / f"bioflo-bird-multiphase-{rpm}-rpm" / f"bioflo-bird-multiphase-{rpm}-rpm.tar.gz"
        print(f"\n• Streaming {rpm} RPM from {tar_path.name}...")
        t0 = time.time()
        states, times = ingest_bird_tar_streaming(tar_path, grid_indices, n_cells)
        dt = time.time() - t0
        cases.append(
            {
                "case_id": f"bird_{rpm}rpm",
                "rpm": rpm,
                "times": times,
                "states": states,
            }
        )
        print(f"  ✓ bird_{rpm}rpm: {len(times)} snapshots (t={times[0]:.4f}..{times[-1]:.4f}s), shape={tuple(states.shape)} in {dt:.1f}s")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "bird_multiphase_sweep_dataset.pt"
    payload = {
        "cases": cases,
        "channel_names": CHANNEL_NAMES,
        "fluid_mask": torch.from_numpy(fluid_mask),
        "grid_dim": GRID_DIM,
        "n_cells": n_cells,
        "cell_centers": torch.from_numpy(cell_coords),
    }
    torch.save(payload, out_path)
    total_snaps = sum(len(c["times"]) for c in cases)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n✓ Saved {out_path} ({size_mb:.1f} MB, {len(cases)} cases, {total_snaps} snapshots) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
