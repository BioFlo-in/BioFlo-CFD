#!/usr/bin/env python3
"""
BiRD Multiphase Stirred-Tank Case Builder & Kaggle Cloud Deployment:
  1. Uses BiRDMeshAdapter to generate system/blockMeshDict for 3 operating speeds:
     - 250 RPM, 350 RPM, 550 RPM
  2. Configures clean OpenFOAM Eulerian-Eulerian cases under outputs/bird_cases/
     with orig0 -> 0, updated MRFProperties omega, and stopAt endTime.
  3. Uploads the configured BiRD cases bundle as a Kaggle Dataset
     (ajitsheoran/bioflo-bird-multiphase-cases).
  4. Deploys 3 standalone Kaggle CPU kernels running OpenFOAM two-phase Eulerian CFD.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from nlss.dataset.bird_mesh_adapter import StirredTankSpec, BiRDMeshAdapter

TEMPLATE_CASE = BASE_DIR / "openfoam_cases" / "bird_stirred_tank"
BIRD_CASES_OUT = BASE_DIR / "outputs" / "bird_cases"
KERNELS_ROOT = BASE_DIR / "outputs" / "kaggle" / "kernels"
DATASET_SLUG = "bioflo-bird-multiphase-cases"
KAGGLE_OWNER = os.environ.get("KAGGLE_OWNER", "ajitsheoran")

BIRD_RUNS = [
    {"name": "bird_150rpm", "slug": "bioflo-bird-multiphase-150-rpm", "rpm": 150, "end_time": 5.0, "write_interval": 0.1},
    {"name": "bird_250rpm", "slug": "bioflo-bird-multiphase-250-rpm", "rpm": 250, "end_time": 5.0, "write_interval": 0.1},
    {"name": "bird_350rpm", "slug": "bioflo-bird-multiphase-350-rpm", "rpm": 350, "end_time": 5.0, "write_interval": 0.1},
    {"name": "bird_450rpm", "slug": "bioflo-bird-multiphase-450-rpm", "rpm": 450, "end_time": 5.0, "write_interval": 0.1},
    {"name": "bird_550rpm", "slug": "bioflo-bird-multiphase-550-rpm", "rpm": 550, "end_time": 5.0, "write_interval": 0.1},
]


def build_bird_cases() -> Path:
    """Builds clean BiRD OpenFOAM multiphase cases with BiRDMeshAdapter blockMeshDict."""
    BIRD_CASES_OUT.mkdir(parents=True, exist_ok=True)
    adapter = BiRDMeshAdapter()
    spec = StirredTankSpec(Dt=0.30, Da=0.10, H=0.45, C=[0.15], nbaffles=4)

    for run in BIRD_RUNS:
        case_dir = BIRD_CASES_OUT / run["name"]
        if case_dir.exists():
            shutil.rmtree(case_dir)
        shutil.copytree(TEMPLATE_CASE, case_dir)

        # Remove any non-OpenFOAM warm-start 0/ files and restore clean orig0/ -> 0/
        zero_dir = case_dir / "0"
        if zero_dir.exists():
            shutil.rmtree(zero_dir)
        shutil.copytree(case_dir / "orig0", zero_dir)

        # Generate BiRD blockMeshDict
        adapter.generate_blockmesh_dict(spec, case_dir / "system" / "blockMeshDict")

        # Update omega in constant/MRFProperties (rad/s)
        omega = 2.0 * math.pi * (run["rpm"] / 60.0)
        mrf_path = case_dir / "constant" / "MRFProperties"
        mrf_txt = mrf_path.read_text(encoding="utf-8")
        mrf_txt = re.sub(r"omega\s+[^;]+;", f"omega     {omega:.4f};", mrf_txt)
        mrf_path.write_text(mrf_txt, encoding="utf-8")

        # Update controlDict: stopAt endTime, endTime, writeInterval
        ctrl_path = case_dir / "system" / "controlDict"
        ctrl_txt = ctrl_path.read_text(encoding="utf-8")
        ctrl_txt = re.sub(r"stopAt\s+[^;]+;", "stopAt          endTime;", ctrl_txt)
        ctrl_txt = re.sub(r"endTime\s+[^;]+;", f"endTime         {run['end_time']:.2f};", ctrl_txt)
        ctrl_txt = re.sub(r"writeInterval\s+[^;]+;", f"writeInterval   {run['write_interval']};", ctrl_txt)
        ctrl_path.write_text(ctrl_txt, encoding="utf-8")

        # Update decomposeParDict for 4-core Kaggle CPU (upstream BiRD defaults to 104 HPC ranks)
        decomp_path = case_dir / "system" / "decomposeParDict"
        if decomp_path.exists():
            decomp_txt = decomp_path.read_text(encoding="utf-8")
            decomp_txt = re.sub(r"numberOfSubdomains\s+\d+;", "numberOfSubdomains 4;", decomp_txt)
            decomp_txt = re.sub(r"method\s+\w+;", "method          scotch;", decomp_txt)
            decomp_path.write_text(decomp_txt, encoding="utf-8")

        # Update phaseProperties twoPhaseSystem type and velocityGroupCoeffs formFactor for OpenFOAM v2406
        phase_path = case_dir / "constant" / "phaseProperties"
        if phase_path.exists():
            phase_txt = phase_path.read_text(encoding="utf-8")
            phase_txt = re.sub(
                r"type\s+interfaceCompositionPhaseChangePopulationBalanceMultiphaseSystem;",
                "type    populationBalanceTwoPhaseSystem;",
                phase_txt,
            )
            if "formFactor" not in phase_txt:
                phase_txt = re.sub(
                    r"(shapeModel\s+spherical;)",
                    r"\1\n        formFactor           0.5235987756;",
                    phase_txt,
                )
            phase_txt = re.sub(r"\bdSph\b", "d", phase_txt)
            if "Sct" not in phase_txt:
                phase_txt = re.sub(
                    r"(residualAlpha\s+1e-6;)",
                    r"\1\n    Sct             0.7;",
                    phase_txt,
                )
            phase_txt = re.sub(
                r"type\s+Grace;",
                "type            IshiiZuber;",
                phase_txt,
            )
            phase_txt = re.sub(
                r"\bLaakkonen\b",
                "LaakkonenAlopaeusAittamaa",
                phase_txt,
            )
            if "\nheatTransfer\n" not in phase_txt and "\nheatTransfer(" not in phase_txt:
                ht_block = (
                    "heatTransfer\n"
                    "(\n"
                    "    (gas in liquid)\n"
                    "    {\n"
                    "        type            RanzMarshall;\n"
                    "        residualAlpha   1e-4;\n"
                    "    }\n\n"
                    "    (liquid in gas)\n"
                    "    {\n"
                    "        type            RanzMarshall;\n"
                    "        residualAlpha   1e-4;\n"
                    "    }\n"
                    ");\n\n"
                )
                phase_txt = phase_txt.replace("heatTransfer.gas", ht_block + "heatTransfer.gas", 1)
            phase_path.write_text(phase_txt, encoding="utf-8")

        # Update thermophysicalProperties energy model for OpenFOAM v2406 (hConst requires sensibleEnthalpy)
        for thermo_name in ("thermophysicalProperties.gas", "thermophysicalProperties.liquid"):
            thermo_path = case_dir / "constant" / thermo_name
            if thermo_path.exists():
                thermo_txt = thermo_path.read_text(encoding="utf-8")
                thermo_txt = re.sub(
                    r"energy\s+sensibleInternalEnergy;",
                    "energy          sensibleEnthalpy;",
                    thermo_txt,
                )
                thermo_path.write_text(thermo_txt, encoding="utf-8")

        # Update fvSchemes divSchemes for OpenFOAM v2406 population balance transport
        fv_schemes_path = case_dir / "system" / "fvSchemes"
        if fv_schemes_path.exists():
            fv_txt = fv_schemes_path.read_text(encoding="utf-8")
            if "alphaRhoPhi.*,f" not in fv_txt:
                fv_txt = fv_txt.replace(
                    '"div\\(alphaPhi.*,f.*\\)"',
                    '"div\\(alphaRhoPhi.*,f.*\\)"      Gauss upwind;\n    "div\\(alphaPhi.*,f.*\\)"',
                    1,
                )
                fv_schemes_path.write_text(fv_txt, encoding="utf-8")

        # Update controlDict writeInterval so snapshots are saved within Kaggle's 10.5h budget
        ctrl_path = case_dir / "system" / "controlDict"
        if ctrl_path.exists():
            ctrl_txt = ctrl_path.read_text(encoding="utf-8")
            ctrl_txt = re.sub(r"stopAt\s+[^;]+;", "stopAt          endTime;", ctrl_txt)
            ctrl_txt = re.sub(r"writeInterval\s+[^;]+;", "writeInterval   0.005;", ctrl_txt)
            ctrl_path.write_text(ctrl_txt, encoding="utf-8")

        print(f"  ✓ Built BiRD case {case_dir.name} ({run['rpm']} RPM, omega={omega:.3f} rad/s)")

    return BIRD_CASES_OUT


def upload_bird_dataset(api: KaggleApi) -> None:
    """Uploads outputs/bird_cases to Kaggle Datasets."""
    meta_path = BIRD_CASES_OUT / "dataset-metadata.json"
    meta = {
        "title": "BioFlo BiRD Multiphase Stirred Tank Cases",
        "id": f"{KAGGLE_OWNER}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Check if dataset already exists
    existing = subprocess.run(
        ["kaggle", "datasets", "status", f"{KAGGLE_OWNER}/{DATASET_SLUG}"],
        capture_output=True, text=True
    )
    if existing.returncode == 0:
        print(f"• Updating existing Kaggle dataset {KAGGLE_OWNER}/{DATASET_SLUG}...")
        res = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(BIRD_CASES_OUT), "-m", "Update BiRD multiphase cases", "--dir-mode", "zip"],
            capture_output=True, text=True
        )
    else:
        print(f"• Creating new Kaggle dataset {KAGGLE_OWNER}/{DATASET_SLUG}...")
        res = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(BIRD_CASES_OUT), "--dir-mode", "zip"],
            capture_output=True, text=True
        )
    print("  " + res.stdout.strip())
    if res.stderr:
        print("  STDERR: " + res.stderr.strip())
    if res.returncode != 0:
        raise RuntimeError(f"Failed to upload BiRD dataset to Kaggle: {res.stderr}")


def generate_bird_notebook(run: dict) -> dict:
    name = run["name"]
    slug = run["slug"]
    rpm = run["rpm"]

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# BioFlo BiRD Multiphase Stirred Tank ({rpm} RPM)\n",
                f"- **Case:** `{name}`\n",
                f"- **Agitation Speed:** {rpm} RPM\n",
                "- **Solver:** OpenFOAM v2406 `multiphaseEulerFoam` / `reactingTwoPhaseEulerFoam`\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!wget -q -O - https://dl.openfoam.com/add-debian-repo.sh | bash > /dev/null 2>&1\n",
                "!apt-get update -qq && apt-get install -y -qq openfoam2406-default > /dev/null 2>&1\n",
                "!. /usr/lib/openfoam/openfoam2406/etc/bashrc && which blockMesh multiphaseEulerFoam reactingTwoPhaseEulerFoam || true\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import glob, os, shutil\n",
                f"matches = glob.glob('/kaggle/input/**/{name}', recursive=True)\n",
                f"assert matches, 'Case {name} not found in /kaggle/input!'\n",
                "src = matches[0]\n",
                "dst = '/kaggle/working/case'\n",
                "if os.path.exists(dst): shutil.rmtree(dst)\n",
                "shutil.copytree(src, dst)\n",
                "!chmod -R 777 /kaggle/working/case\n",
                "!ls -la /kaggle/working/case\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "%%bash\n",
                "cd /kaggle/working/case\n",
                ". /usr/lib/openfoam/openfoam2406/etc/bashrc\n",
                "id -u foam >/dev/null 2>&1 || useradd -m -s /bin/bash foam\n",
                "blockMesh -dict system/blockMeshDict > log.blockMesh 2>&1\n",
                "stitchMesh -perfect -overwrite inside_to_hub inside_to_hub_copy > log.stitch1 2>&1 || true\n",
                "stitchMesh -perfect -overwrite hub_to_rotor hub_to_rotor_copy > log.stitch2 2>&1 || true\n",
                "transformPoints \"rotate=((0 0 1)(0 1 0))\" > log.transform 2>&1\n",
                "setFields > log.setFields 2>&1\n",
                "rm -rf 0/meshPhi\n",
                "if [ -f 0/f.gas ] && [ ! -f 0/f.gas.bubbles ]; then cp 0/f.gas 0/f.gas.bubbles; fi\n",
                "SOLVER=$(which reactingTwoPhaseEulerFoam 2>/dev/null || which multiphaseEulerFoam)\n",
                "echo \"Running solver: $SOLVER\"\n",
                "chown -R foam:foam /kaggle/working/case\n",
                "su -s /bin/bash foam -c \". /usr/lib/openfoam/openfoam2406/etc/bashrc && cd /kaggle/working/case && decomposePar -force > log.decomposePar 2>&1\"\n",
                "su -s /bin/bash foam -c \". /usr/lib/openfoam/openfoam2406/etc/bashrc && cd /kaggle/working/case && mpirun --oversubscribe --use-hwthread-cpus -np 4 $SOLVER -parallel > log.solver.kaggle 2>&1\" &\n",
                "FOAM_PID=$!\n",
                "MAX_BUDGET=38000\n",
                "while kill -0 $FOAM_PID 2>/dev/null; do\n",
                "    if grep -q 'FOAM FATAL' log.solver.kaggle; then\n",
                "        tail -n 35 log.solver.kaggle\n",
                "        kill -9 $FOAM_PID 2>/dev/null || true\n",
                "        exit 1\n",
                "    fi\n",
                "    if [ $SECONDS -ge $MAX_BUDGET ]; then\n",
                "        sed -i 's/stopAt[[:space:]]\\+[^;]*;/stopAt          writeNow;/' system/controlDict\n",
                "        for _w in $(seq 1 24); do\n",
                "            kill -0 $FOAM_PID 2>/dev/null || break\n",
                "            sleep 5\n",
                "        done\n",
                "        kill -15 $FOAM_PID 2>/dev/null || true\n",
                "        break\n",
                "    fi\n",
                "    sleep 20\n",
                "done\n",
                "wait $FOAM_PID 2>/dev/null || true\n",
                "reconstructPar -newTimes || true\n",
                "rm -rf processor*\n",
                "foamListTimes | tail -n 10\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                f"out_tar = '/kaggle/working/{slug}.tar.gz'\n",
                "!tar -czf {out_tar} -C /kaggle/working/case .\n",
                "!ls -lh {out_tar}\n",
            ],
        },
    ]

    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main():
    print("=" * 80)
    print("BioFlo-CFD & BiRD: Build Cases & Deploy Multiphase Sweep to Kaggle")
    print("=" * 80)

    print("\n[1/3] Building BiRD multiphase OpenFOAM cases locally...")
    build_bird_cases()

    api = KaggleApi()
    api.authenticate()

    print("\n[2/3] Uploading BiRD cases dataset to Kaggle...")
    upload_bird_dataset(api)

    print("\n[3/3] Deploying BiRD multiphase kernels to Kaggle...")
    for i, run in enumerate(BIRD_RUNS, 1):
        slug = run["slug"]
        kernel_dir = KERNELS_ROOT / slug
        kernel_dir.mkdir(parents=True, exist_ok=True)
        nb_file = f"{slug}.ipynb"
        (kernel_dir / nb_file).write_text(json.dumps(generate_bird_notebook(run), indent=1), encoding="utf-8")

        meta = {
            "id": f"{KAGGLE_OWNER}/{slug}",
            "title": f"BioFlo BiRD Multiphase ({run['rpm']} RPM)",
            "code_file": nb_file,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [f"{KAGGLE_OWNER}/{DATASET_SLUG}"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        print(f"  [{i}/{len(BIRD_RUNS)}] Pushing {slug}...")
        res = subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], capture_output=True, text=True)
        print("    " + res.stdout.strip())
        if res.stderr:
            print("    STDERR: " + res.stderr.strip())
        time.sleep(2)


if __name__ == "__main__":
    main()
