#!/usr/bin/env python3
"""
Dense Multi-RPM CSTR Sweep Deployment to Kaggle Cloud:
Deploys 6 intermediate turbulent RPM cases resuming from ajitsheoran/bioflo-cstr-3d-checkpoint:
  - 200 RPM, 250 RPM, 350 RPM, 400 RPM, 500 RPM, 550 RPM
Combined with existing 120, 300, 450 (held-out), and 600 RPM runs, this creates a dense
50-RPM-spaced dataset with writeInterval=0.01s (100 phase-resolving snapshots per RPM).
"""

import json
import math
import os
import subprocess
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

BASE_DIR = Path(__file__).resolve().parent.parent
KERNELS_ROOT = BASE_DIR / "outputs" / "kaggle" / "kernels"

TARGET_RPMS = [200, 250, 350, 400, 500, 550]

CASES = [
    {
        "slug": f"bioflo-cstr-dense-sweep-{rpm}-rpm",
        "title": f"BioFlo CSTR Dense Sweep ({rpm} RPM)",
        "rpm": rpm,
        "omega": -2.0 * math.pi * (rpm / 60.0),
        "nu": 1e-6,
        "end_time": 4.90,
        "write_interval": 0.01,
    }
    for rpm in TARGET_RPMS
]


def generate_notebook(case_info: dict) -> dict:
    slug = case_info["slug"]
    title = case_info["title"]
    omega = case_info["omega"]
    nu = case_info["nu"]
    end_time = case_info["end_time"]
    write_interval = case_info["write_interval"]

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# {title}\n",
                f"- **Agitation Speed:** {case_info['rpm']} RPM (`omega = {omega:.4f} rad/s`)\n",
                f"- **Viscosity:** `nu = {nu:g} m^2/s`\n",
                f"- **Sampling:** `t = 3.90 -> {end_time:.2f} s` at `dt_write = {write_interval} s` (100 snapshots)\n",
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
                "!which interFoam 2>/dev/null || . /usr/lib/openfoam/openfoam2406/etc/bashrc && echo 'OpenFOAM v2406 ready'\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os, glob\n",
                "case_candidates = glob.glob('/kaggle/input/**/case', recursive=True)\n",
                "if not case_candidates:\n",
                "    dicts = glob.glob('/kaggle/input/**/system/controlDict', recursive=True)\n",
                "    if dicts:\n",
                "        case_candidates = [os.path.dirname(os.path.dirname(dicts[0]))]\n",
                "!mkdir -p /kaggle/working/case\n",
                "if case_candidates:\n",
                "    src = case_candidates[0]\n",
                "    !cp -rf {src}/* /kaggle/working/case/\n",
                "else:\n",
                "    archives = glob.glob('/kaggle/input/**/*.tar.gz', recursive=True) + glob.glob('/kaggle/input/**/*.zip', recursive=True)\n",
                "    assert len(archives) > 0, 'No case files found in /kaggle/input!'\n",
                "    !tar -xzf {archives[0]} -C /kaggle/working/\n",
                "!chmod -R 777 /kaggle/working/case\n",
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
                "LATEST_TIME=$(foamListTimes | tail -n 1)\n",
                f'sed -i -E "s/omega\\s+[^;]+;/omega       {omega:.4f};/" constant/MRFProperties\n',
                f'sed -i -E "s/nu\\s+[^;]+;/nu              {nu:g};/" constant/transportProperties\n',
                "sed -i -E 's/startFrom\\s+[^;]+;/startFrom       latestTime;/' system/controlDict\n",
                f"sed -i -E 's/endTime\\s+[^;]+;/endTime         {end_time:.2f};/' system/controlDict\n",
                f"sed -i -E 's/writeInterval\\s+[^;]+;/writeInterval   {write_interval};/' system/controlDict\n",
                "rm -rf processor*\n",
                "decomposePar -time \"$LATEST_TIME\" -force > log.decomposePar 2>&1\n",
                "ls -d processor* || (cat log.decomposePar && exit 1)\n",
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
                "export OMPI_ALLOW_RUN_AS_ROOT=1\n",
                "export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1\n",
                "mpirun --oversubscribe --use-hwthread-cpus -np 4 interFoam -parallel > log.interFoam.kaggle 2>&1 &\n",
                "FOAM_PID=$!\n",
                "MAX_BUDGET=38000\n",
                "while kill -0 $FOAM_PID 2>/dev/null; do\n",
                "    if grep -q 'FOAM FATAL' log.interFoam.kaggle; then\n",
                "        tail -n 30 log.interFoam.kaggle\n",
                "        kill -9 $FOAM_PID 2>/dev/null || true\n",
                "        exit 1\n",
                "    fi\n",
                "    if [ $SECONDS -ge $MAX_BUDGET ]; then\n",
                "        kill -2 $FOAM_PID 2>/dev/null || true\n",
                "        sleep 10\n",
                "        kill -15 $FOAM_PID 2>/dev/null || true\n",
                "        break\n",
                "    fi\n",
                "    sleep 20\n",
                "done\n",
                "wait $FOAM_PID 2>/dev/null || true\n",
                "reconstructPar -newTimes\n",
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
    print("BioFlo-CFD: Dense Multi-RPM CSTR Sweep Deployment to Kaggle")
    print("=" * 80)
    api = KaggleApi()
    api.authenticate()

    results = []
    for i, case_info in enumerate(CASES, 1):
        slug = case_info["slug"]
        title = case_info["title"]
        kernel_dir = KERNELS_ROOT / slug
        kernel_dir.mkdir(parents=True, exist_ok=True)

        nb_filename = f"{slug}.ipynb"
        with open(kernel_dir / nb_filename, "w", encoding="utf-8") as f:
            json.dump(generate_notebook(case_info), f, indent=1)

        meta = {
            "id": f"ajitsheoran/{slug}",
            "title": title,
            "code_file": nb_filename,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": ["ajitsheoran/bioflo-cstr-3d-checkpoint"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        with open(kernel_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[{i}/{len(CASES)}] Pushing {slug}...")
        res = subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], capture_output=True, text=True)
        print("  " + res.stdout.strip())
        if res.stderr:
            print("  STDERR: " + res.stderr.strip())
        time.sleep(2)
        try:
            st = str(api.kernels_status(f"ajitsheoran/{slug}").status)
        except Exception as e:
            st = f"Pushed ({e})"
        results.append((slug, case_info["rpm"], st))

    print("\nSummary:")
    for slug, rpm, st in results:
        print(f"  {rpm} RPM | {slug:<32} | {st} | https://www.kaggle.com/code/ajitsheoran/{slug}")


if __name__ == "__main__":
    main()
