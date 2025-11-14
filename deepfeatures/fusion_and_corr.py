# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
import pandas as pd

# ---------- FUSÃO ----------
def merge_radiomics_deep(df_rad: pd.DataFrame, df_deep: pd.DataFrame) -> pd.DataFrame:
    if df_rad is None:  return df_deep.copy()
    if df_deep is None: return df_rad.copy()
    df_deep = df_deep.drop_duplicates("nodule_id", keep="first").reset_index(drop=True)
    df_rad  = df_rad.drop_duplicates("nodule_id", keep="first").reset_index(drop=True)

    keys = ["nodule_id","patient_id"]
    # tenta merge com y se existir dos dois lados
    if "y" in df_rad.columns and "y" in df_deep.columns:
        try:
            return pd.merge(df_rad, df_deep, on=keys+["y"], how="inner", validate="one_to_one")
        except Exception:
            pass
    return pd.merge(df_rad, df_deep, on=keys, how="inner", validate="one_to_one")

# ---------- CORRELAÇÃO INTRA-BLOCO ----------
class IntraBlockCorrelator:
    """Poda r<->r e df<->df acima de um threshold. Guarda relatório em .dropped_."""
    def __init__(self, within_thresh: float = 0.90, method: str = "pearson"):
        self.within = float(within_thresh)
        self.method = method.lower()
        self.keep_r_, self.keep_d_, self.dropped_ = [], [], []

    @staticmethod
    def _z(X): return (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-12)
    def _rank(self, v):
        o = np.argsort(v); r = np.empty_like(o, dtype=float); r[o] = np.arange(1, len(v)+1); return r

    def _corr(self, X, method):
        if method == "spearman":
            XR = np.vstack([self._rank(X[:, j]) for j in range(X.shape[1])]).T
            return np.corrcoef(self._z(XR), rowvar=False)
        return np.corrcoef(self._z(X), rowvar=False)

    def _prune(self, df, cols, tag):
        if len(cols) <= 1: return cols
        X = df[cols].to_numpy(np.float32)
        var = np.nanvar(X, 0); mask = var > 1e-12
        cols = [c for c, k in zip(cols, mask) if k]; X = X[:, mask]
        C = self._corr(X, self.method)
        order = np.argsort(-np.nanvar(X, 0))
        idx2col = {i:c for i,c in enumerate(cols)}; dropped=set(); keep=[]
        for i in order:
            ci = idx2col[i]
            if ci in dropped: continue
            keep.append(ci)
            for j in range(C.shape[1]):
                if j==i: continue
                cj = idx2col[j]
                if cj in dropped: continue
                corr = abs(C[i,j])
                if np.isfinite(corr) and corr >= self.within:
                    self.dropped_.append((ci, cj, float(corr), tag)); dropped.add(cj)
        return keep

    def fit(self, df: pd.DataFrame):
        self.dropped_.clear()
        rcols = [c for c in df.columns if c.startswith("r_")]
        dcols = [c for c in df.columns if c.startswith("df_") and not c.startswith("df_pca_")]
        self.keep_r_ = self._prune(df, rcols, "radiomics") if rcols else []
        self.keep_d_ = self._prune(df, dcols, "deep") if dcols else []
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        meta = [c for c in df.columns if not (c.startswith("r_") or c.startswith("df_"))]
        keep = meta + self.keep_r_ + self.keep_d_ + [c for c in df.columns if c.startswith("df_pca_")]
        return df[keep].copy()

# ---------- PCA (NumPy SVD) no bloco deep ----------
class DeepBlockPCA:
    def __init__(self, n_components: int = 256, standardize: bool = True):
        self.n, self.standardize = int(n_components), bool(standardize)
        self.mean_, self.sd_, self.components_ = None, None, None

    def fit(self, df: pd.DataFrame):
        Xd = df[[c for c in df.columns if c.startswith("df_") and not c.startswith("df_pca_")]]
        if Xd.empty: return self
        X = Xd.to_numpy(np.float32)
        self.mean_ = X.mean(0, keepdims=True); Xc = X - self.mean_
        if self.standardize:
            self.sd_ = Xc.std(0, keepdims=True) + 1e-12; Xc = Xc / self.sd_
        k = min(self.n, Xc.shape[0], Xc.shape[1])
        _,_,Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:k, :]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.components_ is None: return df.copy()
        meta_and_r = [c for c in df.columns if not (c.startswith("df_") and not c.startswith("df_pca_"))]
        Xd = df[[c for c in df.columns if c.startswith("df_") and not c.startswith("df_pca_")]].to_numpy(np.float32)
        Xc = Xd - self.mean_;  Xc = Xc / self.sd_ if self.sd_ is not None else Xc
        Z = Xc @ self.components_.T
        pca_cols = [f"df_pca_{i:03d}" for i in range(Z.shape[1])]
        return pd.concat([df[meta_and_r].reset_index(drop=True),
                          pd.DataFrame(Z, columns=pca_cols)], axis=1)
