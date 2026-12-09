"""preprocess.py — 스마트폰 피부 사진 전처리 (학습 데이터와 앱 입력에 똑같이 사용)

목적: 폰 기종·조명·배경이 달라도 모델이 '같은 기준의 사진'을 보게 만들기.

순서
  1) 흰 배경 찾기     사진 테두리와 이어진 거의 흰색(RGB 모두 ≥ 240) 영역 = 배경, 7×7 팽창(JPEG 번짐 포함)
  2) 조명 색 보정     Shades of Gray(p=6)로 피부 영역의 조명 색을 추정 → 데이터셋 평균 조명(cc_target)에 맞춤
                     회색 기준(고전 SoG)은 피부색·홍반까지 지우므로 쓰지 않음
  3) 밝기 대비 보정   LAB의 L 채널에만 CLAHE(clip 2.0, 8×8) → 색(a, b)은 그대로
  4) 노이즈 줄이기    bilateral 필터(d=7, σcolor=40, σspace=7) → 병변 경계는 남기고 JPEG 노이즈만 줄임
  5) 배경 채우기      흰 배경을 피부 평균색으로 채움 → 흰 배경 비율로 질환을 맞히는 지름길 차단

사용법
  # 1) 기준 조명(cc_target) 계산 → cc_params.json
  python preprocess.py fit --src data/Processed --out cc_params.json
  # 2) 폴더 전체 전처리 (<src>/<질환 폴더>/*.jpg 구조 유지)
  python preprocess.py run --src data/Processed --dst data/Preprocessed --params cc_params.json
  # 3) 사진 한 장 (앱 입력)
  python preprocess.py one --img photo.jpg --params cc_params.json --dst out.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ 입출력
def imread_rgb(path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)            # 한글·공백 경로 대응
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"이미지를 읽을 수 없음: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path, rgb: np.ndarray, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"저장 실패: {path}")
    buf.tofile(str(path))


def list_images(src) -> list[Path]:
    return sorted(p for p in Path(src).expanduser().rglob("*")
                  if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."))


# ------------------------------------------------------------------ 1) 흰 배경
def foreground_mask(rgb: np.ndarray, white_thr: int = 240) -> np.ndarray:
    """True = 피부. 테두리와 이어진 '거의 흰색'만 배경으로 봄 (병변 안의 흰 각질은 건드리지 않음)."""
    white = (rgb.min(axis=2) >= white_thr).astype(np.uint8)
    _, lab = cv2.connectedComponents(white, connectivity=8)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fg = ~np.isin(lab, border[border != 0])
    if fg.mean() < 0.05:                                    # 거의 전부 흰색이면 마스크 포기
        fg = np.ones_like(fg)
    return fg


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """배경을 7×7로 팽창해 JPEG 경계 번짐까지 배경으로 처리한 피부 마스크."""
    fg = foreground_mask(rgb)
    bg = cv2.dilate((~fg).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return ~bg if bg.mean() > 0.05 else fg


# ------------------------------------------------------------------ 2) 조명 색 보정
def estimate_illum(rgb: np.ndarray, mask: np.ndarray, p: int = 6) -> np.ndarray:
    """Shades of Gray 조명 추정 (피부 영역만). 단위 벡터 = 조명의 '색'만 남김."""
    px = rgb[mask].astype(np.float32) if mask.any() else rgb.reshape(-1, 3).astype(np.float32)
    illum = np.power(np.mean(np.power(px, p), axis=0), 1.0 / p)
    return illum / (np.linalg.norm(illum) + 1e-6)


def shades_of_gray(rgb: np.ndarray, mask: np.ndarray, target, p: int = 6) -> np.ndarray:
    """채널마다 (기준 조명 / 이 사진 조명)을 곱함 = 조명 패턴의 역을 곱하는 보정."""
    gain = np.asarray(target, np.float32) / (estimate_illum(rgb, mask, p) + 1e-6)
    return np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def fit_cc_target(paths) -> np.ndarray:
    """데이터셋 평균 조명 = 사진별 조명 단위 벡터의 평균."""
    ills = [estimate_illum(im, foreground_mask(im)) for im in (imread_rgb(p) for p in paths)]
    t = np.mean(ills, axis=0)
    return t / np.linalg.norm(t)


# ------------------------------------------------------------------ 3)·4)
def clahe_l(rgb: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def bilateral(rgb: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(rgb, d=7, sigmaColor=40, sigmaSpace=7)


# ------------------------------------------------------------------ 전체 파이프라인
def preprocess(rgb: np.ndarray, cc_target, *, clip: float = 2.0, size: int | None = None) -> np.ndarray:
    mask = skin_mask(rgb)
    out = shades_of_gray(rgb, mask, cc_target)              # 2) 조명 색
    out = clahe_l(out, clip)                                # 3) 밝기 대비 (L만)
    out = bilateral(out).copy()                             # 4) 노이즈
    out[~mask] = out[mask].mean(axis=0).astype(np.uint8)    # 5) 배경 채우기
    if size:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return out


def blur_score(rgb: np.ndarray) -> float:
    """라플라시안 분산 (피부 영역, 작을수록 흐림). 앱에서 '다시 찍기' 안내에 사용."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fg = foreground_mask(rgb)
    return float(cv2.Laplacian(g, cv2.CV_32F)[fg].var())


def square(rgb: np.ndarray, size: int = 512) -> np.ndarray:
    """정사각형이 아니면 흰 여백을 붙여 정사각형으로 → 1)에서 배경으로 잡혀 피부색으로 채워짐."""
    h, w = rgb.shape[:2]
    if h != w:
        s = max(h, w)
        pad = np.full((s, s, 3), 255, np.uint8)
        pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = rgb
        rgb = pad
    interp = cv2.INTER_AREA if rgb.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(rgb, (size, size), interpolation=interp)


def preprocess_file(img_path, params: dict, size: int = 512) -> tuple[np.ndarray, dict]:
    """앱 입력용: EXIF 회전 반영 → 정사각형 512 → 같은 전처리.
    흐린 사진(학습 사진 하위 2%보다 흐림)은 걸러내지 않고 경고만 표시하고 그대로 진행."""
    with Image.open(img_path) as im:
        rgb = square(np.array(ImageOps.exif_transpose(im).convert("RGB")), size)
    blur = blur_score(rgb)
    info = {"blur": blur, "warn_blur": blur < params.get("blur_min", 0.0)}
    return preprocess(rgb, params["cc_target"], clip=params.get("clip", 2.0)), info


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit");  f.add_argument("--src", required=True); f.add_argument("--out", default="cc_params.json")
    r = sub.add_parser("run");  r.add_argument("--src", required=True); r.add_argument("--dst", required=True)
    r.add_argument("--params", default="cc_params.json"); r.add_argument("--size", type=int, default=None)
    o = sub.add_parser("one");  o.add_argument("--img", required=True); o.add_argument("--dst", required=True)
    o.add_argument("--params", default="cc_params.json")
    a = ap.parse_args()

    if a.cmd == "fit":
        paths = list_images(a.src)
        t = fit_cc_target(paths)
        blur_min = float(np.quantile([blur_score(square(imread_rgb(p))) for p in paths], 0.02))   # 앱과 같은 크기(512)에서 측정
        Path(a.out).write_text(json.dumps({"cc_target": t.tolist(), "clip": 2.0, "blur_min": blur_min}, indent=2))
        print(f"{len(paths)}장 → cc_target = {np.round(t, 4).tolist()}, 흐림 기준 = {blur_min:.1f}  저장: {a.out}")
    elif a.cmd == "run":
        P = json.loads(Path(a.params).read_text())
        src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
        paths = list_images(src)
        for i, p in enumerate(paths, 1):
            imwrite_rgb(dst / p.relative_to(src), preprocess(imread_rgb(p), P["cc_target"], clip=P.get("clip", 2.0), size=a.size))
            if i % 200 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)}")
        print(f"완료: {dst}")
    else:
        P = json.loads(Path(a.params).read_text())
        out, info = preprocess_file(a.img, P)
        imwrite_rgb(a.dst, out)
        print(f"저장: {a.dst}  흐림 점수 {info['blur']:.1f}" + ("  ⚠ 흐린 사진: 다시 찍기 권장" if info["warn_blur"] else ""))


if __name__ == "__main__":
    main()
