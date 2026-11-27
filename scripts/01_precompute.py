#!/usr/bin/env python3
"""
CellScope - Step 1: precompute the dot-plot table (PROTOTYPE, PBMC 3k demo dataset)

What it does (follows decisions P2 and P3 in decisions.txt):
  1. Loads RAW counts of PBMC 3k (2,700 cells) from Scanpy's dataset loader.
  2. Takes cell-type labels from Scanpy's processed PBMC 3k (Louvain clusters
     annotated in the Scanpy clustering tutorial).
  3. Normalizes: total-count to 10,000 per cell, then log1p.
  4. For every gene x cell type computes:
       mean_expr     = mean of log1p-normalized values over ALL cells of that type (zeros included)
       pct_expressed = % of cells of that type with raw count >= 1
       n_cells       = number of cells of that type
  5. Writes three files into ../data/ :
       dotplot_long.csv  - long table (P3 format) for the record / later pipeline
       dotplot_web.json  - compact version the web page will read
       metadata.json     - dataset info shown in the app

Run from the cellscope/ folder:
    python scripts/01_precompute.py
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc

OUT_DIR = Path(__file__).resolve().parent.parent / "data"

TARGET_SUM = 1e4          # total-count normalization target (P2)
MIN_CELLS_PER_GENE = 3    # drop genes seen in fewer than 3 cells (keeps files small)
CHECK_GENES = ["CD3E", "IL7R", "MS4A1", "CD79A", "NKG7", "LYZ"]  # printed for sanity check only


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load data -------------------------------------------------------
    print("Loading datasets (first run downloads them, needs internet)...")
    raw = sc.datasets.pbmc3k()              # raw counts, 2700 cells
    labeled = sc.datasets.pbmc3k_processed()  # QC-filtered cells + 'louvain' labels
    print(f"raw:     {raw.n_obs} cells x {raw.n_vars} genes")
    print(f"labeled: {labeled.n_obs} cells; obs columns = {list(labeled.obs.columns)}")

    if "louvain" not in labeled.obs.columns:
        sys.exit("ERROR: 'louvain' column not found in the processed dataset. "
                 "Paste the obs columns printed above and I will adjust the script.")

    common = raw.obs_names.intersection(labeled.obs_names)
    print(f"cells present in both: {len(common)}")
    if len(common) == 0:
        sys.exit("ERROR: no shared cell barcodes between raw and labeled data.")

    adata = raw[common].copy()
    adata.obs["cell_type"] = labeled.obs.loc[common, "louvain"].astype(str).values
    adata.var_names_make_unique()

    # ---- 2. Raw counts as CSR float64 --------------------------------------
    counts = adata.X
    counts = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
    counts = counts.astype(np.float64)

    sample = counts.data[:10000]
    if not np.allclose(sample, np.round(sample)):
        sys.exit("ERROR: X does not look like raw integer counts. Do not continue.")

    # ---- 3. Normalize: total-count 1e4, then log1p (P2) --------------------
    lib = np.asarray(counts.sum(axis=1)).ravel()
    if (lib == 0).any():
        sys.exit("ERROR: some cells have zero total counts.")
    norm = sp.csr_matrix(sp.diags(TARGET_SUM / lib) @ counts)
    norm.data = np.log1p(norm.data)

    # ---- 4. Filter rarely detected genes -----------------------------------
    cells_per_gene = np.asarray((counts > 0).sum(axis=0)).ravel()
    keep = cells_per_gene >= MIN_CELLS_PER_GENE
    counts = counts[:, keep]
    norm = norm[:, keep]
    var = adata.var.loc[keep]
    symbols = var.index.to_numpy()
    if "gene_ids" in var.columns:
        gene_ids = var["gene_ids"].astype(str).to_numpy()
    else:
        print("WARNING: no 'gene_ids' column; using symbols as gene_id.")
        gene_ids = symbols
    print(f"genes kept: {keep.sum()} of {len(keep)} (detected in >= {MIN_CELLS_PER_GENE} cells)")

    # ---- 5. Per cell type: mean_expr, pct_expressed, n_cells ---------------
    labels = adata.obs["cell_type"].to_numpy()
    cell_types = sorted(set(labels))
    n_cells, mean_rows, pct_rows = [], [], []
    for ct in cell_types:
        idx = np.where(labels == ct)[0]
        n_cells.append(len(idx))
        mean_rows.append(np.asarray(norm[idx].mean(axis=0)).ravel())
        pct_rows.append(np.asarray((counts[idx] > 0).sum(axis=0)).ravel() / len(idx) * 100.0)
    mean_mat = np.vstack(mean_rows)   # shape: (n_cell_types, n_genes)
    pct_mat = np.vstack(pct_rows)

    # ---- 6. Write long CSV (P3 format) -------------------------------------
    frames = []
    for i, ct in enumerate(cell_types):
        frames.append(pd.DataFrame({
            "gene_id": gene_ids,
            "gene_symbol": symbols,
            "cell_type": ct,
            "cell_type_CL_id": "",   # left empty on purpose: not verified yet, we do not guess
            "mean_expr": mean_mat[i].round(4),
            "pct_expressed": pct_mat[i].round(2),
            "n_cells": n_cells[i],
        }))
    long_df = pd.concat(frames, ignore_index=True)
    long_df.to_csv(OUT_DIR / "dotplot_long.csv", index=False)

    # ---- 7. Write compact JSON for the web page ----------------------------
    genes = {}
    for j, sym in enumerate(symbols):
        genes[sym] = {
            "id": str(gene_ids[j]),
            "mean": np.round(mean_mat[:, j], 3).tolist(),
            "pct": np.round(pct_mat[:, j], 1).tolist(),
        }
    web = {"cell_types": cell_types, "n_cells": n_cells, "genes": genes}
    with open(OUT_DIR / "dotplot_web.json", "w", encoding="utf-8") as f:
        json.dump(web, f, separators=(",", ":"), ensure_ascii=False)

    # ---- 8. Metadata (fields marked TO_VERIFY must be checked by a human) --
    metadata = {
        "dataset_title": "PBMC 3k (10x Genomics) - Scanpy tutorial version",
        "role": "DEMO dataset for the prototype only (not the final dataset)",
        "organism": "Homo sapiens",
        "n_cells": int(adata.n_obs),
        "n_genes_in_table": int(keep.sum()),
        "n_cell_types": len(cell_types),
        "cell_type_counts": dict(zip(cell_types, n_cells)),
        "normalization": "raw counts -> total-count normalize to 10,000 per cell -> log1p",
        "mean_expression_definition": "mean of log1p-normalized values over all cells of the type (zeros included)",
        "expression_fraction_definition": "% of cells of the type with raw count >= 1",
        "annotation_source": "TO_VERIFY (Louvain clusters labeled in the Scanpy clustering tutorial; confirm in the tutorial text)",
        "source_url": "TO_VERIFY",
        "doi": "TO_VERIFY",
        "license": "TO_VERIFY",
        "n_donors": "TO_VERIFY",
        "date_processed": date.today().isoformat(),
        "scanpy_version": sc.__version__,
    }
    with open(OUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # ---- 9. Sanity printout (bring this back to me) ------------------------
    print("\n=== cell types and cell counts ===")
    for ct, n in zip(cell_types, n_cells):
        print(f"  {ct:<22} {n}")

    present = [g for g in CHECK_GENES if g in genes]
    missing = [g for g in CHECK_GENES if g not in genes]
    if missing:
        print(f"\nCheck genes not found in table: {missing}")
    if present:
        sub = long_df[long_df["gene_symbol"].isin(present)]
        print("\n=== pct_expressed (%) for check genes ===")
        print(sub.pivot(index="gene_symbol", columns="cell_type", values="pct_expressed").round(1).to_string())
        print("\n=== mean_expr for check genes ===")
        print(sub.pivot(index="gene_symbol", columns="cell_type", values="mean_expr").round(2).to_string())

    print("\n=== output files ===")
    for name in ["dotplot_long.csv", "dotplot_web.json", "metadata.json"]:
        p = OUT_DIR / name
        print(f"  {name:<20} {p.stat().st_size / 1024:.0f} KB")
    print("\nDone.")


if __name__ == "__main__":
    main()
