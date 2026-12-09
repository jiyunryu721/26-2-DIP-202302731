"""scci_filter.py — SCCI로 만든 피부색 변환 사진을 검사하고 우리 전처리로 마무리

SCCI(피부색 변환 증강, MICCAI 2026)는 공개 가중치가 없어 저자 코드로 직접 학습(12 epoch)해
학습(train) 원본에서만 사진을 만들었습니다. 이 스크립트는 그 결과를
  1) 검사  : 병변 구조가 원본과 같은지(피부 영역 흑백 상관 ≥ 0.85),
             색이 실제로 바뀌었는지(피부 평균 a*, b* 변화 ≥ 1) → 아니면 버림
  2) 마무리: preprocess.py 와 똑같은 전처리(조명 색 보정 → CLAHE → bilateral → 배경 채우기)
  3) 채우기: 질환마다 목표 장수(기본: labels.csv 의 학습 장수)가 될 때까지 원본 + SCCI 사진으로,
             원본마다 고르게 돌아가며 채움 (검증·시험 환자는 들어가지 않음)

입력
  --raw-dir   전처리 전 원본 폴더 (<질환 폴더>/*.jpg)
  --scci-dir  SCCI 결과 폴더 (파일 이름: <원본 이름>_aug_<번호>.jpg, 앞에 'AD__' 같은 접두어가 있어도 됨)
  --labels    split_balance.py 가 만든 labels.csv (학습 원본·환자 확인용)
사용법
  python scci_filter.py --raw-dir data/Processed --scci-dir scci_output \
      --labels data/Balanced/labels.csv --params cc_params.json --dst data/Balanced
결과
  <dst>/train_scci/<질환 폴더>/...    <dst>/labels_scci.csv

참고: 우리 실험에서는 SCCI를 넣어도 성능이 오르지 않았습니다(0.359 → 0.345).
      조명 색 보정이 SCCI가 바꾼 피부색을 상당 부분 다시 맞추고, 병변 색도 함께 바뀌는 사진이 있었기 때문으로 봅니다.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from preprocess import imread_rgb, imwrite_rgb, list_images, preprocess, skin_mask

AUG_RE = re.compile(r"^(?:[A-Z]{2,4}__)?(.*?)_aug_?\d*$")


def check(src: np.ndarray, aug: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(흑백 상관, 피부 평균 a*·b* 변화량). 상관이 낮으면 병변 모양·결이 망가진 것."""
    g1 = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)[mask].astype(float)
    g2 = cv2.cvtColor(aug, cv2.COLOR_RGB2GRAY)[mask].astype(float)
    corr = float(np.corrcoef(g1, g2)[0, 1]) if g1.std() > 0 and g2.std() > 0 else 0.0
    l1 = cv2.cvtColor(src, cv2.COLOR_RGB2LAB)[mask][:, 1:].astype(float).mean(0)
    l2 = cv2.cvtColor(aug, cv2.COLOR_RGB2LAB)[mask][:, 1:].astype(float).mean(0)
    return corr, float(np.abs(l1 - l2).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--scci-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--params", default="cc_params.json")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--min-corr", type=float, default=0.85)
    ap.add_argument("--min-shift", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    P = json.loads(Path(a.params).read_text())
    dst = Path(a.dst).expanduser()

    L = pd.read_csv(a.labels)
    tr = L[(L.split == "train") & (L.augmented == 0)]
    target = int(L[L.split == "train"].label.value_counts().max())
    info = {Path(s).stem: r for s, r in zip(tr.source, tr.itertuples())}      # 학습 원본만 허용
    raw = {p.stem: p for p in list_images(a.raw_dir)}

    cand: dict[str, list[Path]] = {}
    for f in list_images(a.scci_dir):
        m = AUG_RE.match(f.stem)
        if m and m.group(1) in info and m.group(1) in raw:
            cand.setdefault(m.group(1), []).append(f)
    print(f"SCCI 사진 {sum(map(len, cand.values()))}장 (학습 원본 {len(cand)}장에서 생성)")

    out_root = dst / "train_scci"
    if out_root.exists():
        shutil.rmtree(out_root)
    rows, n_bad, n_all = [], 0, 0
    for r in tr.itertuples():                                                 # 원본(전처리된 학습 사진) 그대로
        to = out_root / Path(r.path).parent.name / Path(r.path).name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst / r.path, to)
        rows.append(dict(path=str(to.relative_to(dst)), label=r.label, split="train",
                         patient_id=r.patient_id, source=r.source, augmented=0, scci=0))

    for lab, g in tr.groupby("label"):
        need, got = target - len(g), 0
        stems = [s for s in cand if info[s].label == lab]
        rng.shuffle(stems)
        pools = {s: list(rng.permutation(cand[s])) for s in stems}
        while got < need and any(pools.values()):
            for s in stems:                                                   # 원본마다 고르게
                if got >= need or not pools[s]:
                    continue
                f = pools[s].pop()
                src = imread_rgb(raw[s])
                aug = imread_rgb(f)
                if aug.shape[:2] != src.shape[:2]:
                    aug = cv2.resize(aug, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
                mask = skin_mask(src)
                corr, shift = check(src, aug, mask)
                n_all += 1
                if corr < a.min_corr or shift < a.min_shift:
                    n_bad += 1
                    continue
                r = info[s]
                to = out_root / Path(r.path).parent.name / f"{s}_scci{got:03d}.jpg"
                imwrite_rgb(to, preprocess(aug, P["cc_target"], clip=P.get("clip", 2.0)))
                rows.append(dict(path=str(to.relative_to(dst)), label=lab, split="train",
                                 patient_id=r.patient_id, source=r.source, augmented=1, scci=1))
                got += 1
        if got < need:
            print(f"  [경고] {lab}: {need}장 중 {got}장만 채움 (SCCI 사진을 더 만들어 주세요)")

    N = pd.DataFrame(rows)
    out = pd.concat([N, L[L.split != "train"].assign(scci=0)], ignore_index=True)
    assert not set(N.patient_id) & set(L[L.split != "train"].patient_id), "검증·시험 환자가 섞였습니다!"
    out.to_csv(dst / "labels_scci.csv", index=False, encoding="utf-8-sig")
    print(f"검사 {n_all}장 중 {n_bad}장 버림 (상관 < {a.min_corr} 또는 색 변화 < {a.min_shift})")
    print(pd.crosstab(N.label, N.scci).rename(columns={0: "원본", 1: "SCCI"}).to_string())
    print(f"저장: {out_root}\n      {dst / 'labels_scci.csv'}")


if __name__ == "__main__":
    main()
