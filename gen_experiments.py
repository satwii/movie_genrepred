"""
gen_experiments.py - Assembles 02_Experiments.ipynb from cell generators.
Run:  python gen_experiments.py
"""
import json, os

from gen_exp_cells import get_title_cell, get_shared_setup_cell, get_exp1_cells, get_exp2_cells
from gen_exp_cells2 import get_exp3_cells, get_exp4_cells
from gen_exp_cells3 import get_exp5_cells, get_exp6_cells

cells = []
cells.append(get_title_cell())
cells.append(get_shared_setup_cell())
cells.extend(get_exp1_cells())
cells.extend(get_exp2_cells())
cells.extend(get_exp3_cells())
cells.extend(get_exp4_cells())
cells.extend(get_exp5_cells())
cells.extend(get_exp6_cells())

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "cells": cells
}

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'notebooks')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, '02_Experiments.ipynb')

with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Generated: {out_path}")
print(f"Total cells: {len(cells)}")
