"""split_balance.py — 환자 단위 분할 + 학습 데이터 질환별 균형 맞추기

1) 환자 단위 7:1:2 분할 (StratifiedGroupKFold)
   한 환자의 사진이 여러 장이라, 사진 단위로 섞으면 같은 환자가 학습과 시험에 같이 들어가
   병이 아니라 '그 사람'을 외워 점수가 부풀려짐 → 환자는 섞지 않고, 질환 비율은 유지.
2) 학습(train) 사진만 질환별로 가장 많은 질환 수까지 늘림
   회전 ±20°(빈 모서리는 반사로 채움), 상하·좌우 뒤집기, 면적 60~100% 자르기, 아주 약한 색 변화.
   검증·시험 사진은 원본 그대로 (늘리거나 바꾸면 점수가 부풀려짐).

사용법
  python split_balance.py --src data/Preprocessed --meta data/SkinDisNet_Metadata.csv \
      --image-col <파일명 컬럼> --patient-col <환자 ID 컬럼> --dst data/Balanced
결과
  <dst>/train|val|test/<질환 폴더>/...    labels.csv (path, label, split, patient_id, source, augmented)
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from preprocess import IMG_EXTS, imread_rgb, imwrite_rgb

import cv2

CODE_RE = re.compile(r"\(([A-Za-z]{2,4})\)")


def key(name: str) -> str:
    """'AD (12).jpg' / 'AD_12' / 'ad12.JPG' → 'ad12' (메타데이터와 파일명 맞추기)."""
    return re.sub(r"[^0-9a-z]", "", Path(str(name)).stem.lower())


def scan(src: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        m = CODE_RE.search(d.name)
        lab = m.group(1).upper() if m else d.name
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXTS and not f.name.startswith("."):
                rows.append(dict(path=str(f), folder=d.name, label=lab, key=key(f.name)))
    return pd.DataFrame(rows)


def patient_split(df: pd.DataFrame, test=0.2, val=0.1, seed=42) -> pd.Series:
    y, g = df.label.values, df.patient_id.values

    def hold(idx, frac, s):
        k = max(2, round(1 / frac))
        _, h = next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s).split(np.zeros(len(idx)), y[idx], g[idx]))
        return idx[h]

    idx = np.arange(len(df))
    te = hold(idx, test, seed)
    rest = np.setdiff1d(idx, te)
    va = hold(rest, val / (1 - test), seed + 1)
    split = pd.Series("train", index=df.index)
    split.iloc[te], split.iloc[va] = "test", "val"
    sets = {s: set(df.patient_id[split == s]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["test"] or sets["train"] & sets["val"] or sets["val"] & sets["test"]), "환자 겹침!"
    return split


def augment(rgb: np.ndarray, rng) -> np.ndarray:
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-20, 20), 1.0)
    out = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)   # 새 흰 모서리 안 생기게
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1, :]
    s = np.sqrt(rng.uniform(0.6, 1.0))                                         # 면적 60~100%
    ch, cw = int(h * s), int(w * s)
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    out = cv2.resize(np.ascontiguousarray(out[y0:y0 + ch, x0:x0 + cw]), (w, h), interpolation=cv2.INTER_AREA)
    out = out.astype(np.float32)                                               # 약한 밝기·대비 ±15%
    out = (out - out.mean()) * rng.uniform(0.85, 1.15) + out.mean() * rng.uniform(0.85, 1.15)
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.9, 1.1)                                       # 채도 ±10%
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-3.6, 3.6)) % 180                 # 색조 ±0.02
    return cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2RGB)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--image-col", required=True)
    ap.add_argument("--patient-col", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    rng = np.random.default_rng(a.seed)

    df = scan(src)
    meta = pd.read_csv(a.meta)
    meta["key"] = meta[a.image_col].astype(str).map(key)
    df = df.merge(meta.drop_duplicates("key")[["key", a.patient_col]], on="key", how="left")
    df["patient_id"] = df[a.patient_col].astype(str)
    miss = df[a.patient_col].isna()
    df.loc[miss, "patient_id"] = [f"unknown_{i}" for i in range(miss.sum())]   # 못 맞춘 사진은 각자 한 환자로
    print(f"사진 {len(df)}장, 환자 {df.patient_id.nunique()}명 (메타데이터 매칭 {1 - miss.mean():.1%})")
    df["split"] = patient_split(df, seed=a.seed)

    if dst.exists():
        shutil.rmtree(dst)
    rows = []
    for r in df.itertuples():
        to = dst / r.split / r.folder / Path(r.path).name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.path, to)
        rows.append(dict(path=str(to.relative_to(dst)), label=r.label, split=r.split,
                         patient_id=r.patient_id, source=Path(r.path).name, augmented=0))

    tr = df[df.split == "train"]
    target = int(tr.label.value_counts().max())
    for lab, g in tr.groupby("label"):
        g = g.reset_index(drop=True)
        need = target - len(g)
        if need <= 0:
            continue
        order = np.concatenate([rng.permutation(len(g)) for _ in range(need // len(g) + 1)])[:need]  # 원본을 고르게
        n_src = {}
        for i in order:
            r = g.iloc[i]
            n_src[i] = n_src.get(i, 0) + 1
            to = dst / "train" / r.folder / f"{Path(r.path).stem}_aug{n_src[i]:03d}.jpg"
            imwrite_rgb(to, augment(imread_rgb(r.path), rng))
            rows.append(dict(path=str(to.relative_to(dst)), label=lab, split="train",
                             patient_id=r.patient_id, source=Path(r.path).name, augmented=1))

    L = pd.DataFrame(rows)
    L.to_csv(dst / "labels.csv", index=False, encoding="utf-8-sig")
    tab = pd.crosstab(L.label, [L.split, L.augmented])
    print(f"\n학습 목표: 질환마다 {target}장\n{tab.to_string()}\n저장: {dst / 'labels.csv'}")


if __name__ == "__main__":
    main()
