# -*- coding: utf-8 -*-
from __future__ import annotations
import os, argparse, configparser
import numpy as np
import pandas as pd
import torch

from .deep_from_npz import DeepExtractor
from .fusion_and_corr import merge_radiomics_deep, IntraBlockCorrelator, DeepBlockPCA

def _ensure_dir(p): d = os.path.dirname(p);  os.makedirs(d, exist_ok=True) if d else None

def main(cfg_path: str):
    cp = configparser.ConfigParser(inline_comment_prefixes=(";","#"))
    cp.read(cfg_path)

    # paths
    io = cp["io"]; cols = cp["columns"]
    manifest_csv    = io.get("manifest_csv")
    deep_csv        = io.get("deep_csv")
    radiomics_csv   = io.get("radiomics_csv", fallback=None)
    fused_csv       = io.get("fused_csv")
    fused_clean_csv = io.get("fused_clean_csv")

    # colunas (label é opcional)
    col_nid = cols.get("nodule_id")
    col_pid = cols.get("patient_id")
    col_npz = cols.get("npz_path")
    col_ci  = cols.get("center_index")           # pode não existir
    col_mask= cols.get("mask_npz")               # opcional (ex.: nodule_mask_npz)
    col_y   = cols.get("label", fallback=None)   # opcional

    # switches
    fusion_enabled = cp.getboolean("fusion","enabled",fallback=True)
    corr_enabled   = cp.getboolean("correlation","enabled",fallback=True)

    # manifest
    if not os.path.exists(manifest_csv):
        raise FileNotFoundError(f"manifest_csv não existe: {manifest_csv}")
    man = pd.read_csv(manifest_csv)
    if man.duplicated(col_nid).any():
        man = man.drop_duplicates(col_nid, keep="first").reset_index(drop=True)

    # centers map (se existir)
    centers_path = cp.get("centers","path", fallback="dataset_nodules/dataset_centers.npz")
    centers_map = {}
    if centers_path and os.path.exists(centers_path):
        try:
            npz = np.load(centers_path, allow_pickle=True)
            if "centers" in npz.files:
                obj = npz["centers"].item() if getattr(npz["centers"], "dtype", None) == object else npz["centers"]
                if isinstance(obj, dict):
                    centers_map = {str(k): int(v) for k,v in obj.items()}
            elif set(["nodule_id","center_index"]).issubset(npz.files):
                ids = npz["nodule_id"].tolist(); cts = npz["center_index"].tolist()
                centers_map = {str(k): int(v) for k,v in zip(ids, cts)}
            elif len(npz.files) >= 2:
                A,B = npz[npz.files[0]].tolist(), npz[npz.files[1]].tolist()
                centers_map = {str(k): int(v) for k,v in zip(A,B)}
            if centers_map:
                print(f"[info] centers: {len(centers_map)} nódulos carregados de {centers_path}")
        except Exception as e:
            print(f"[warn] falha a ler centers ({centers_path}): {e}")

    # radiomics (só se fusion)
    df_rad = None
    if fusion_enabled:
        if not radiomics_csv or not os.path.exists(radiomics_csv):
            raise FileNotFoundError(f"radiomics_csv não existe: {radiomics_csv}")
        df_rad = pd.read_csv(radiomics_csv).drop_duplicates("nodule_id", keep="first")

    # device
    dev_cfg = cp.get("deep","device",fallback="cpu").lower()
    device = "cuda" if (dev_cfg=="cuda" and torch.cuda.is_available()) else "cpu"
    if dev_cfg=="cuda" and device=="cpu":
        print("[warn] CUDA indisponível, a correr em CPU")

    # modo / params
    mode = cp.get("deep","mode",fallback="2.5d").lower()
    k    = cp.getint("deep","k_slices",fallback=9)
    overwrite = cp.getboolean("deep","overwrite",fallback=True)

    # extração deep (sempre reescreve se overwrite=True)
    if overwrite or not os.path.exists(deep_csv):
        print("[info] extraindo deep (overwrite=True)...")
        extractor = DeepExtractor(mode=mode, k_slices=k, device=device)
        df_deep = extractor.extract_batch(
            man, col_npz, col_ci, col_nid, col_pid, col_y,
            col_mask=col_mask, centers_map=centers_map
        )
        df_deep = df_deep.drop_duplicates("nodule_id", keep="first")
        _ensure_dir(deep_csv); df_deep.to_csv(deep_csv, index=False); print(f"[ok] salvo: {deep_csv}")
    else:
        print(f"[info] reutilizar {deep_csv}")
        df_deep = pd.read_csv(deep_csv).drop_duplicates("nodule_id", keep="first")

    # base
    fused = df_deep.copy()
    if fusion_enabled and df_rad is not None:
        fused = merge_radiomics_deep(df_rad, df_deep)
    _ensure_dir(fused_csv); fused.to_csv(fused_csv, index=False); print(f"[ok] salvo: {fused_csv}")

    # correlação opcional
    if corr_enabled:
        within = cp.getfloat("correlation","within_thresh",fallback=0.90)
        method = cp.get("correlation","method",fallback="pearson")
        correl = IntraBlockCorrelator(within_thresh=within, method=method).fit(fused)
        fused = correl.transform(fused)
        if correl.dropped_:
            rep = pd.DataFrame(correl.dropped_, columns=["kept","dropped","|corr|","block"])
            _ensure_dir("DF_CSVs/correlation_report.csv")
            rep.to_csv("DF_CSVs/correlation_report.csv", index=False)
            print(f"[ok] salvo: DF_CSVs/correlation_report.csv (removidas {len(rep)})")

    # PCA=256 sempre no bloco deep
    ncomp = cp.getint("pca","n_components",fallback=256)
    pca = DeepBlockPCA(n_components=ncomp, standardize=True).fit(fused)
    fused_clean = pca.transform(fused)
    _ensure_dir(fused_clean_csv); fused_clean.to_csv(fused_clean_csv, index=False); print(f"[ok] salvo: {fused_clean_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
