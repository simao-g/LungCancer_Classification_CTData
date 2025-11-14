# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# torchvision ResNet101
try:
    from torchvision.models import resnet101, ResNet101_Weights
except Exception:
    resnet101 = None
    ResNet101_Weights = None

# ----------------- NPZ LOADERS -----------------
def _load_volume_from_npz(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    keys = list(data.files)
    pref = ["volume","default","masked","patch","patches","image","img","arr_0"]
    chosen = next((k for k in pref if k in data), (keys[0] if len(keys)==1 else None))
    if chosen is None:
        raise KeyError(f"{npz_path} sem chave reconhecida; tem {keys}")
    vol = data[chosen]
    # normaliza para (Z,H,W)
    if vol.ndim == 4:
        if vol.shape[0] == 1:   vol = vol[0]
        elif vol.shape[-1] == 1: vol = vol[..., 0]
        else: vol = vol[0] if vol.shape[0] < vol.shape[1] else vol[..., 0]
    if vol.ndim == 2:
        vol = vol[None, ...]
    if vol.ndim != 3:
        raise ValueError(f"shape inesperado em {npz_path}: {vol.shape}, esperado (Z,H,W)")
    return vol.astype(np.float32)

def _load_mask_from_npz(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    keys = list(data.files)
    pref = ["mask","masked","seg","label","labels","arr_0"]
    chosen = next((k for k in pref if k in data), (keys[0] if len(keys)==1 else None))
    if chosen is None:
        raise KeyError(f"{npz_path} (máscara) sem chave reconhecida; tem {keys}")
    m = data[chosen]
    if m.ndim == 4:
        if m.shape[0] == 1:   m = m[0]
        elif m.shape[-1] == 1: m = m[..., 0]
        else: m = m[0] if m.shape[0] < m.shape[1] else m[..., 0]
    if m.ndim == 2:
        m = m[None, ...]
    if m.ndim != 3:
        raise ValueError(f"máscara com shape inesperado {m.shape} em {npz_path}")
    return (m > 0).astype(np.uint8)

def _infer_center_index(vol: np.ndarray, mask_npz_path: str | None) -> int:
    if mask_npz_path and os.path.exists(mask_npz_path):
        try:
            m = _load_mask_from_npz(mask_npz_path)
            areas = m.reshape(m.shape[0], -1).sum(1)
            zc = int(areas.argmax())
            return max(0, min(zc, vol.shape[0]-1))
        except Exception:
            pass
    return int(vol.shape[0] // 2)

# ----------------- EXTRACTOR -----------------
class DeepExtractor:
    """
    mode: '2d' | '2.5d'
      - 2d  : extrai features de TODAS as slices e agrega por média
      - 2.5d: slab k-slices centrado (requer centro; aqui é inferido se faltar)
    """
    def __init__(self, mode="2.5d", k_slices=9, device="cpu"):
        self.mode = mode.lower()
        self.k = int(k_slices)
        self.device = torch.device(device)

        if resnet101 is None:
            raise RuntimeError("torchvision.resnet101 indisponível")
        weights = ResNet101_Weights.DEFAULT if ResNet101_Weights is not None else None
        m = resnet101(weights=weights)
        in_ch = 1 if self.mode == "2d" else self.k
        W = m.conv1.weight.data  # (64,3,7,7)
        if W.shape[1] != in_ch:
            if self.mode == "2d":
                m.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
                with torch.no_grad():
                    m.conv1.weight[:] = W.mean(1, keepdim=True)
            else:
                m.conv1 = nn.Conv2d(self.k, 64, 7, stride=2, padding=3, bias=False)
                with torch.no_grad():
                    m.conv1.weight[:] = W.mean(1, keepdim=True).repeat(1, self.k, 1, 1)
        m.fc = nn.Identity()
        self.model = m.to(self.device).eval()
        self.out_dim = 2048

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        mu = x.mean(); sd = x.std() + 1e-6
        return ((x - mu) / sd).astype(np.float32)

    def _stack_2p5d(self, vol: np.ndarray, zc: int) -> np.ndarray:
        k = self.k; hlf = k // 2
        zmin = max(0, zc - hlf); zmax = min(vol.shape[0], zc + hlf + 1)
        stk = vol[zmin:zmax]
        if stk.shape[0] < k:
            pad_b = max(0, hlf - (zc - zmin))
            pad_a = max(0, (zc + hlf + 1) - zmax)
            stk = np.pad(stk, ((pad_b, pad_a), (0, 0), (0, 0)), mode="edge")
        return self._zscore(stk)

    def _forward_batch_2d(self, batch: np.ndarray, bs: int = 64) -> np.ndarray:
        # batch: (N,C,H,W) -> percorre em mini-batches para poupar memória
        outs = []
        for i in range(0, batch.shape[0], bs):
            sl = batch[i:i+bs]
            x = torch.from_numpy(sl).to(self.device)
            with torch.no_grad():
                f = self.model(x).cpu().numpy()
            outs.append(f)
        return np.concatenate(outs, axis=0)

    def extract_batch(self, manifest: pd.DataFrame,
                      col_npz: str, col_zc: str | None,
                      col_nid: str, col_pid: str, col_y: str | None = None,
                      col_mask: str | None = None,
                      centers_map: dict[str,int] | None = None) -> pd.DataFrame:
        rows = []
        has_zc = (col_zc is not None) and (col_zc in manifest.columns)
        has_mask = (col_mask is not None) and (col_mask in manifest.columns)

        for _, r in manifest.iterrows():
            npz_path = r[col_npz]
            if not os.path.exists(npz_path):
                print(f"[warn] npz não encontrado: {npz_path}")
                continue

            vol = _load_volume_from_npz(npz_path)  # (Z,H,W)

            # determinar centro (prioridade: centers_map -> CSV -> máscara -> meio)
            nid = str(r[col_nid])
            zc = None
            if centers_map and nid in centers_map:
                zc = int(centers_map[nid])
            if zc is None and has_zc:
                try:
                    zval = r[col_zc]
                    if not (isinstance(zval, str) and zval.strip().lower() == "__auto__"):
                        if pd.notna(zval): zc = int(zval)
                except Exception:
                    pass
            if zc is None:
                mask_path = r[col_mask] if has_mask else None
                zc = _infer_center_index(vol, mask_path)
            zc = max(0, min(int(zc), vol.shape[0]-1))

            # extrair features
            if self.mode == "2d":
                slices = [self._zscore(vol[z])[None, ...] for z in range(vol.shape[0])]  # (N,1,H,W)
                feat = self._forward_batch_2d(np.stack(slices, 0)).mean(0)
            else:  # 2.5D
                stk = self._stack_2p5d(vol, zc)     # (k,H,W)
                feat = self._forward_batch_2d(stk[None, ...])[0]

            # linha de saída (y é opcional)
            row = {"nodule_id": r[col_nid], "patient_id": r[col_pid]}
            if col_y and (col_y in manifest.columns):
                try:
                    val = r[col_y]
                    row["y"] = int(val) if pd.notna(val) else None
                except Exception:
                    row["y"] = None
            for i, v in enumerate(feat):
                row[f"df_{i:04d}"] = float(v)
            rows.append(row)

        return pd.DataFrame(rows)
