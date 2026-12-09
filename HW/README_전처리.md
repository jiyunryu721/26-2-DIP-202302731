# 전처리 (Preprocessing)

스마트폰으로 찍은 피부 사진은 폰 기종, 조명, 배경이 제각각입니다. 이 폴더의 코드는 모델이 **같은 기준의 사진**을 보도록 맞추는 전처리입니다. 학습 데이터와 앱 입력에 똑같이 사용합니다.

| 파일 | 하는 일 |
|---|---|
| `preprocess.py` | 흰 배경 찾기 → 조명 색 보정(Shades of Gray) → CLAHE(밝기만) → bilateral 필터 → 배경을 피부 평균색으로 채우기 |
| `split_balance.py` | 환자 단위 7:1:2 분할, 학습 사진만 질환별 장수 맞추기(회전·뒤집기·자르기) |
| `scci_filter.py` | SCCI로 만든 피부색 변환 사진 검사(구조·색 변화) 후 같은 전처리로 마무리 |

## 실행 순서

```bash
pip install opencv-python numpy pandas pillow scikit-learn
python preprocess.py fit --src data/Processed --out cc_params.json
python preprocess.py run --src data/Processed --dst data/Preprocessed --params cc_params.json
python split_balance.py --src data/Preprocessed --meta data/SkinDisNet_Metadata.csv --image-col <파일명 컬럼> --patient-col <환자 컬럼> --dst data/Balanced
python scci_filter.py --raw-dir data/Processed --scci-dir scci_output --labels data/Balanced/labels.csv --params cc_params.json --dst data/Balanced
```

앱에서 사진 한 장을 처리할 때:

```python
from preprocess import preprocess_file
import json
img, info = preprocess_file("photo.jpg", json.load(open("cc_params.json")))
if info["warn_blur"]:
    print("사진이 흐립니다. 다시 찍어 주세요.")   # 경고만 하고 그대로 진행
```

## 데이터

SkinDisNet: 방글라데시 의대 2곳, 환자 416명, 스마트폰 사진 1,710장, 발진성 피부 질환 6종.
