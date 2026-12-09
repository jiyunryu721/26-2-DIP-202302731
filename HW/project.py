# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# ==================================================================
# 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# project.py와 같은 폴더에 있는 model.pt
MODEL_PATH = os.path.join(BASE_DIR, "model.pt")

LOW_CONF_TOP = 0.50      # 1위 확률이 이보다 낮으면 경고
LOW_CONF_MARGIN = 0.10   # 1위-2위 차이가 이보다 작으면 경고

# --- 문진 점수 -> 확률 보정 변환 ---
BETA = 0.5
MAX_BOOST = 2.0

CLASSES = {  # model.pt 학습 때의 클래스 코드 순서와 같아야 함
    "AD": "아토피 피부염", "CD": "접촉성 피부염", "EC": "습진",
    "SC": "옴", "SD": "지루성 피부염", "TC": "체부백선",
}

# 건강 상태 체크리스트
HEALTH_WEIGHT = 0.25
HEALTH_WEIGHT_DISEASES = ("TC", "SD")
HEALTH_WEIGHTED_ITEMS = {
    "당뇨병",
    "면역저하 상태 또는 면역 관련 질환",
    "면역억제제 복용 또는 면역억제 치료 중",
    "장기간 경구 스테로이드 복용",
}

HEALTH_ALERTS = {
    "당뇨병": "당뇨병이 있는 경우 피부 감염에 취약하거나 상처 회복이 늦어질 수 있습니다. 병변이 지속되거나 악화되면 의료진의 진료를 권장합니다.",
    "면역저하 상태 또는 면역 관련 질환": "면역 기능이 저하된 경우 피부 감염의 위험이나 경과가 달라질 수 있습니다. 새로운 병변이 생기거나 악화되면 조기에 진료받으세요.",
    "면역억제제 복용 또는 면역억제 치료 중": "면역억제 치료는 감염 위험과 피부 증상에 영향을 줄 수 있습니다. 진료 시 치료 및 복용 정보를 의료진에게 알려주세요.",
    "항암 치료 중": "항암 치료 중에는 피부와 면역 상태가 달라질 수 있습니다. 새로 발생한 피부 병변은 담당 의료진과 상의하세요.",
    "장기간 경구 스테로이드 복용": "장기간 경구 스테로이드 사용은 감염 위험과 피부 상태에 영향을 줄 수 있습니다. 임의로 약을 중단하지 말고 진료 시 복용 사실을 알려주세요.",
    "피부 감염이 반복된 경험": "피부 감염이 반복된다면 원인 질환이나 생활·건강 요인을 확인하기 위해 의료진의 평가를 권장합니다.",
}

ALERT_CODES = {
    "excoriation_bleeding": "긁은 상처에서 진물이나 출혈이 있다면 2차 감염 여부를 확인하기 위해 진료를 권장합니다.",
    "bacterial_infection": "진물·노란 딱지·고름은 2차 감염의 징후일 수 있어 의료진의 평가가 필요합니다.",
}

# ==================================================================
# 문진 체크리스트 데이터
# ==================================================================
SECTIONS = [{'name': '① 가려움',
  'questions': [{'id': 'A_Itch|가려움 강도',
                 'item': '가려움 강도',
                 'text': '가려운 정도가 어느 쪽에 가장 가깝나요?',
                 'multi': False,
                 'choices': [{'label': '가렵지 않다', 'code': 'no_itch', 'weight': 0.0, 'diseases': []},
                             {'label': '약간 간지럽지만 신경 쓰이지 않고, 다른 일을 하면 잊는다',
                              'code': 'mild_itch',
                              'weight': 0.1,
                              'diseases': ['SD', 'TC']},
                             {'label': '계속 신경 쓰이고 자꾸 손이 가지만, 참으려면 참을 수 있다',
                              'code': 'moderate_itch',
                              'weight': 0.2,
                              'diseases': ['CD', 'EC']},
                             {'label': '일이나 공부에 집중이 안 되고, 긁지 않고는 버티기 힘들다',
                              'code': 'severe_itch',
                              'weight': 0.3,
                              'diseases': ['AD', 'EC', 'SC']},
                             {'label': '피가 나도록 긁게 되고, 아무것도 못 할 정도로 괴롭다',
                              'code': 'very_severe_itch',
                              'weight': 0.4,
                              'diseases': ['AD', 'EC', 'SC']}]},
                {'id': 'A_Itch|야간 악화',
                 'item': '야간 악화',
                 'text': '밤이나 자려고 누웠을 때 더 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '아니다', 'code': 'no_nocturnal_itch', 'weight': 0.0, 'diseases': []},
                             {'label': '가끔', 'code': 'nocturnal_sometimes', 'weight': 0.1, 'diseases': []},
                             {'label': '거의 매일', 'code': 'nocturnal_itch', 'weight': 0.6, 'diseases': ['SC']}]},
                {'id': 'A_Itch|수면 방해',
                 'item': '수면 방해',
                 'text': '가려워서 잠이 깨거나 잠들기 힘든 날이 일주일에 며칠인가요?',
                 'multi': False,
                 'choices': [{'label': '0일', 'code': 'no_sleep_loss', 'weight': 0.0, 'diseases': []},
                             {'label': '1-3일', 'code': 'sleep_loss_mild', 'weight': 0.1, 'diseases': []},
                             {'label': '4-7일', 'code': 'sleep_loss', 'weight': 0.3, 'diseases': []}]},
                {'id': 'A_Itch|긁은 흔적',
                 'item': '긁은 흔적',
                 'text': '긁어서 상처, 진물, 피가 난 적이 있나요?',
                 'multi': False,
                 'choices': [{'label': '없다', 'code': 'no_excoriation', 'weight': 0.0, 'diseases': []},
                             {'label': '딱지·자국', 'code': 'excoriation', 'weight': 0.1, 'diseases': []},
                             {'label': '진물·피', 'code': 'excoriation_bleeding', 'weight': 0.3, 'diseases': []}]},
                {'id': 'A_Itch|가려움 양상',
                 'item': '가려움 양상',
                 'text': '가려움이 어떻게 느껴지나요?',
                 'multi': False,
                 'choices': [{'label': '간질간질', 'code': 'itch_tickle', 'weight': 0.0, 'diseases': []},
                             {'label': '따끔따끔', 'code': 'itch_stinging', 'weight': 0.25, 'diseases': ['CD']},
                             {'label': '화끈거림', 'code': 'itch_burning', 'weight': 0.25, 'diseases': ['CD']},
                             {'label': '벌레가 기어가는 느낌', 'code': 'itch_crawling', 'weight': 0.25, 'diseases': ['SC']}]},
                {'id': 'A_Itch|일상 지장',
                 'item': '일상 지장',
                 'text': '가려움 때문에 일상에 지장이 있나요?',
                 'multi': False,
                 'choices': [{'label': '없다', 'code': 'daily_impact_none', 'weight': 0.0, 'diseases': []},
                             {'label': '조금', 'code': 'daily_impact_mild', 'weight': 0.1, 'diseases': []},
                             {'label': '꽤', 'code': 'daily_impact_moderate', 'weight': 0.2, 'diseases': []},
                             {'label': '매우', 'code': 'daily_impact_severe', 'weight': 0.3, 'diseases': []}]}]},
 {'name': '② 병변 부위',
  'questions': [{'id': 'C_Distribution|주 병변 부위',
                 'item': '주 병변 부위',
                 'text': '증상이 가장 심한 곳은 어디인가요?',
                 'multi': True,
                 'choices': [{'label': '팔오금·오금(접히는 안쪽)', 'code': 'flexural', 'weight': 0.4, 'diseases': ['AD', 'EC']},
                             {'label': '두피·눈썹·코 옆·귀 뒤', 'code': 'scalp_face', 'weight': 0.6, 'diseases': ['SD']},
                             {'label': '손가락 사이·손목·겨드랑이·배꼽·생식기',
                              'code': 'finger_web_axilla_genital',
                              'weight': 0.6,
                              'diseases': ['SC']},
                             {'label': '시계·귀걸이·장갑·허리띠 닿는 부위', 'code': 'contact_site', 'weight': 0.6, 'diseases': ['CD']},
                             {'label': '몸통·사타구니·허벅지', 'code': 'trunk_groin', 'weight': 0.6, 'diseases': ['TC']},
                             {'label': '손·발', 'code': 'hand_foot', 'weight': 0.2, 'diseases': ['CD', 'EC', 'TC']},
                             {'label': '얼굴·목', 'code': 'face_neck', 'weight': 0.2, 'diseases': ['AD', 'SD', 'CD']}]}]},
 {'name': '③ 사용한 약',
  'questions': [{'id': 'D_Medications|사용한 약',
                 'item': '사용한 약',
                 'text': '지금까지 사용한 약을 모두 골라 주세요',
                 'multi': True,
                 'choices': [{'label': '스테로이드 연고',
                              'code': 'Steroids/Immunomodulators (topical_steroid)',
                              'weight': 0.5,
                              'diseases': ['AD', 'CD', 'EC']},
                             {'label': '면역조절 연고(tacrolimus 등)',
                              'code': 'Steroids/Immunomodulators (calcineurin)',
                              'weight': 0.5,
                              'diseases': ['AD', 'CD', 'EC']},
                             {'label': '항진균제(무좀약, 샴푸 포함)', 'code': 'Antifungals', 'weight': 0.76, 'diseases': ['TC', 'SD']},
                             {'label': '먹는 가려움약(항히스타민)', 'code': 'Antihistamines', 'weight': 0.1, 'diseases': []},
                             {'label': '옴 치료제(permethrin 등)', 'code': 'Antiparasitics', 'weight': 0.76, 'diseases': ['SC']},
                             {'label': '주사형 치료제(dupilumab 등)',
                              'code': 'Steroids/Immunomodulators (biologic)',
                              'weight': 0.5,
                              'diseases': ['AD', 'CD', 'EC']},
                             {'label': '보습제만 사용', 'code': 'emollient_only', 'weight': 0.0, 'diseases': []},
                             {'label': '사용한 약 없음', 'code': 'no_treatment', 'weight': 0.0, 'diseases': []}]}]},
 {'name': '④ 과거력·동반질환',
  'questions': [{'id': 'E_History|알레르기 질환',
                 'item': '알레르기 질환',
                 'text': '진단받은 적 있는 알레르기 질환이 있나요?',
                 'multi': True,
                 'choices': [{'label': '천식', 'code': 'asthma', 'weight': 0.59, 'diseases': ['AD', 'EC']},
                             {'label': '알레르기 비염', 'code': 'allergic_rhinitis', 'weight': 0.59, 'diseases': ['AD', 'EC']},
                             {'label': '식품 알레르기', 'code': 'food_allergy', 'weight': 0.59, 'diseases': ['AD', 'EC']},
                             {'label': '없음', 'code': 'no_allergy_dx', 'weight': 0.0, 'diseases': []}]},
                {'id': 'E_History|가족력',
                 'item': '가족력',
                 'text': '가족 중 아토피·천식·알레르기 비염이 있나요?',
                 'multi': False,
                 'choices': [{'label': '있다', 'code': 'family_atopy', 'weight': 0.59, 'diseases': ['AD', 'EC']},
                             {'label': '없다', 'code': 'no_family_atopy', 'weight': 0.0, 'diseases': []},
                             {'label': '모르겠다', 'code': 'family_atopy_unknown', 'weight': 0.0, 'diseases': []}]},
                {'id': 'E_History|첫 발병 시기',
                 'item': '첫 발병 시기',
                 'text': '처음 증상이 생긴 시기는 언제인가요?',
                 'multi': False,
                 'choices': [{'label': '영유아기', 'code': 'onset_infant', 'weight': 0.49, 'diseases': ['AD']},
                             {'label': '학령기', 'code': 'onset_child', 'weight': 0.49, 'diseases': ['AD']},
                             {'label': '청소년기', 'code': 'onset_teen', 'weight': 0.0, 'diseases': []},
                             {'label': '성인 이후', 'code': 'onset_adult', 'weight': 0.49, 'diseases': ['CD', 'SC', 'TC']}]},
                {'id': 'E_History|경과',
                 'item': '경과',
                 'text': '증상이 어떻게 이어지고 있나요?',
                 'multi': False,
                 'choices': [{'label': '처음 생김', 'code': 'first_episode', 'weight': 0.0, 'diseases': []},
                             {'label': '좋아졌다 나빠졌다 반복', 'code': 'recurrent', 'weight': 0.2, 'diseases': ['AD', 'SD']},
                             {'label': '계속 지속', 'code': 'chronic', 'weight': 0.2, 'diseases': ['AD', 'SD']}]},
                {'id': 'E_History|비듬·지성',
                 'item': '비듬·지성',
                 'text': '비듬이나 기름진 두피·얼굴 피부가 있나요?',
                 'multi': False,
                 'choices': [{'label': '있다', 'code': 'Sebum/Fungal (dandruff, oiliness)', 'weight': 0.69, 'diseases': ['SD']},
                             {'label': '없다', 'code': 'no_sebum', 'weight': 0.0, 'diseases': []}]},
                {'id': 'E_History|동거인 증상',
                 'item': '동거인 증상',
                 'text': '같이 사는 사람 중 비슷하게 가려운 사람이 있나요?',
                 'multi': False,
                 'choices': [{'label': '있다', 'code': 'household_contact', 'weight': 0.68, 'diseases': ['SC']},
                             {'label': '없다', 'code': 'no_household_contact', 'weight': 0.0, 'diseases': []}]},
                {'id': 'E_History|단체생활',
                 'item': '단체생활',
                 'text': '최근 기숙사·군대·요양시설 등 단체생활을 했나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'crowded_living', 'weight': 0.68, 'diseases': ['SC']},
                             {'label': '아니오', 'code': 'no_crowded_living', 'weight': 0.0, 'diseases': []}]},
                {'id': 'E_History|곰팡이 노출',
                 'item': '곰팡이 노출',
                 'text': '무좀, 반려동물 피부병, 공용 샤워·사우나 이용이 있나요?',
                 'multi': False,
                 'choices': [{'label': '해당 없음', 'code': 'no_fungal_exposure', 'weight': 0.0, 'diseases': []},
                             {'label': '무좀 있음', 'code': 'fungal_exposure (tinea_pedis)', 'weight': 0.69, 'diseases': ['TC']},
                             {'label': '반려동물 피부병', 'code': 'fungal_exposure (pet)', 'weight': 0.69, 'diseases': ['TC']},
                             {'label': '공용시설 이용',
                              'code': 'fungal_exposure (shared_facility)',
                              'weight': 0.69,
                              'diseases': ['TC']}]},
                {'id': 'E_History|손 노출 직업',
                 'item': '손 노출 직업',
                 'text': '손을 자주 씻거나 물, 세제, 화학물질을 자주 쓰는 일을 하나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'occupational_exposure', 'weight': 0.68, 'diseases': ['CD', 'EC']},
                             {'label': '아니오', 'code': 'no_occupational_exposure', 'weight': 0.0, 'diseases': []}]},
                ]},
 {'name': '⑤ 악화·유발 요인',
  'questions': [{'id': '6_Triggers|계절',
                 'item': '계절',
                 'text': '어느 계절에 더 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '겨울', 'code': 'winter', 'weight': 0.1, 'diseases': []},
                             {'label': '여름', 'code': 'summer', 'weight': 0.1, 'diseases': []},
                             {'label': '환절기', 'code': 'seasonal_change', 'weight': 0.1, 'diseases': []},
                             {'label': '계절 무관', 'code': 'no_seasonal', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|건조·습도',
                 'item': '건조·습도',
                 'text': '건조한 곳(난방, 에어컨)에서 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'dry_air', 'weight': 0.15, 'diseases': ['AD', 'EC']},
                             {'label': '아니오', 'code': 'no_dry_air', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|먼지·꽃가루',
                 'item': '먼지·꽃가루',
                 'text': '먼지, 꽃가루, 집먼지진드기가 많은 곳에서 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'pollen / dust_mite', 'weight': 0.15, 'diseases': ['AD', 'EC']},
                             {'label': '아니오', 'code': 'no_pollen_dust_mite', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|새 제품',
                 'item': '새 제품',
                 'text': '증상 직전에 바꾼 세제·비누·화장품·향수가 있나요?',
                 'multi': False,
                 'choices': [{'label': '있다',
                              'code': 'detergent / soap / cosmetics / fragrance',
                              'weight': 0.3,
                              'diseases': ['CD']},
                             {'label': '없다', 'code': 'no_new_product', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|금속',
                 'item': '금속',
                 'text': '목걸이, 귀걸이, 시계, 벨트 버클이 닿는 곳이 심한가요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'nickel', 'weight': 0.3, 'diseases': ['CD']},
                             {'label': '아니오', 'code': 'no_nickel', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|직업·취미 노출',
                 'item': '직업·취미 노출',
                 'text': '일이나 취미로 자극물질(염색약, 시멘트, 고무장갑 등)을 만지나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'irritant', 'weight': 0.3, 'diseases': ['CD']},
                             {'label': '아니오', 'code': 'no_irritant', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|세안·목욕',
                 'item': '세안·목욕',
                 'text': '뜨거운 물 샤워나 잦은 세안을 하나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'hot_water_washing', 'weight': 0.1, 'diseases': []},
                             {'label': '아니오', 'code': 'no_hot_water_washing', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|스트레스',
                 'item': '스트레스',
                 'text': '스트레스를 많이 받을 때 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'stress', 'weight': 0.1, 'diseases': []},
                             {'label': '아니오', 'code': 'no_stress', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|수면',
                 'item': '수면',
                 'text': '수면이 부족할 때 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'sleep_deprivation', 'weight': 0.05, 'diseases': []},
                             {'label': '아니오', 'code': 'no_sleep_deprivation', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|땀·운동',
                 'item': '땀·운동',
                 'text': '땀이 나거나 운동 후에 심해지나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'sweat / exercise', 'weight': 0.1, 'diseases': []},
                             {'label': '아니오', 'code': 'no_sweat_exercise', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|긁는 습관',
                 'item': '긁는 습관',
                 'text': '무의식중에 긁거나 문지르는 편인가요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'scratching', 'weight': 0.05, 'diseases': []},
                             {'label': '아니오', 'code': 'no_scratching', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|진물·고름',
                 'item': '진물·고름',
                 'text': '진물이나 노란 딱지, 고름이 있나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'bacterial_infection', 'weight': 0.15, 'diseases': []},
                             {'label': '아니오', 'code': 'no_bacterial_infection', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|최근 감염',
                 'item': '최근 감염',
                 'text': '최근 감기, 수두, 대상포진 등 감염을 앓았나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'viral', 'weight': 0.05, 'diseases': []},
                             {'label': '아니오', 'code': 'no_viral', 'weight': 0.0, 'diseases': []}]},
                {'id': '6_Triggers|전염 정황',
                 'item': '전염 정황',
                 'text': '주변 사람에게 옮거나 옮은 것 같은 정황이 있나요?',
                 'multi': False,
                 'choices': [{'label': '예', 'code': 'contagious', 'weight': 0.3, 'diseases': ['SC', 'TC']},
                             {'label': '아니오', 'code': 'no_contagious', 'weight': 0.0, 'diseases': []}]}]}]


# ==================================================================
# 1. 이미지 보정 / 병변 추출
# ==================================================================
def preprocess(img_rgb, use_clahe=True, gamma=1.0, denoise=True):
    out = img_rgb.copy()
    if not HAS_CV2:
        return out
    if gamma != 1.0:
        table = ((np.arange(256) / 255.0) ** (1 / gamma) * 255).astype("uint8")
        out = cv2.LUT(out, table)
    if use_clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if denoise:
        out = cv2.medianBlur(out, 5)
    return out


def to_hsv(img_rgb):
    """RGB -> HSV. 반환: H(0~360도), S(0~1), V(0~1) float 배열 3개.
    (OpenCV 의 H 는 0~179 이므로 x2 해서 도(degree)로 변환)"""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    return hsv[:, :, 0].astype("float32") * 2.0, hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0


def redness_map(img_rgb, space="LAB"):
    """픽셀별 '붉은 정도' 점수. space: 'LAB'(a* 채널) 또는 'HSV'(채도 x 빨강 색조 근접도)"""
    if space == "HSV":
        h, s, _ = to_hsv(img_rgb)
        red_closeness = np.clip(np.cos(np.deg2rad(h)), 0, None)   # 색조 0°(빨강)=1, 90° 이상=0
        return (s * red_closeness).astype("float32")
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype("float32")
    return lab[:, :, 1]


def segment_lesion(img_rgb, normal_rgb=None, space="LAB"):
    """붉은기 기반 Otsu 임계값 분할 (space: 'LAB' 또는 'HSV'). 반환 (mask, 지표 dict)"""
    if not HAS_CV2:
        return None, {}
    red = redness_map(img_rgb, space)
    if normal_rgb is not None:
        ref_val = float(redness_map(normal_rgb, space).mean())
    else:
        ref_val = float(np.median(red))     # 정상 사진이 없으면 이미지 중앙값을 정상 피부로 가정
    score = np.clip(red - ref_val, 0, None)
    score = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    metrics = {"병변 면적 비율(%)": round(100 * int((mask > 0).sum()) / mask.size, 1),
               "병변 개수": len(contours)}
    if contours:
        c = max(contours, key=cv2.contourArea)
        peri, a = cv2.arcLength(c, True), cv2.contourArea(c)
        metrics["원형도(최대 병변)"] = round(4 * np.pi * a / (peri ** 2 + 1e-6), 2)
    return mask, metrics


def hsv_lesion_stats(img_rgb, mask, normal_rgb=None):
    """병변 vs 주변(정상) 피부의 HSV 평균과 차이. 반환: dict (표시용) 또는 {}"""
    if not HAS_CV2 or mask is None or (mask > 0).sum() == 0:
        return {}
    h, s, v = to_hsv(img_rgb)
    les = mask > 0
    skin = ~les

    def circ_mean(deg):   # 색조는 원형(359°와 1°는 가깝다)이라 원형 평균 사용
        r = np.deg2rad(deg)
        return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)

    out = {"병변 색조 H(°)": round(circ_mean(h[les]), 1),
           "병변 채도 S(%)": round(100 * float(s[les].mean()), 1),
           "병변 명도 V(%)": round(100 * float(v[les].mean()), 1)}
    if normal_rgb is not None:
        hn, sn, vn = to_hsv(normal_rgb)
        ref_h, ref_s, ref_v, ref_name = circ_mean(hn.ravel()), float(sn.mean()), float(vn.mean()), "정상사진"
    elif skin.sum() > 0:
        ref_h, ref_s, ref_v, ref_name = circ_mean(h[skin]), float(s[skin].mean()), float(v[skin].mean()), "병변 밖 피부"
    else:
        return out
    dh = (out["병변 색조 H(°)"] - ref_h + 180) % 360 - 180   # -180~180 로 환산한 색조 차이
    out[f"색조 차이 ΔH(°) (vs {ref_name})"] = round(dh, 1)
    out[f"채도 차이 ΔS(%p) (vs {ref_name})"] = round(100 * (float(s[les].mean()) - ref_s), 1)
    out[f"명도 차이 ΔV(%p) (vs {ref_name})"] = round(100 * (float(v[les].mean()) - ref_v), 1)
    return out


def overlay(img_rgb, mask):
    if mask is None:
        return img_rgb
    out = img_rgb.copy()
    out[mask > 0] = (0.5 * out[mask > 0] + 0.5 * np.array([0, 255, 0])).astype("uint8")
    return out

# ==================================================================
# 2. 분류 모델 (model.pt)
# ==================================================================
@st.cache_resource
def load_model():
    """model.pt 가 있으면 ResNet18 로드, 없으면 None(임시값 모드)."""
    if not (HAS_TORCH and os.path.exists(MODEL_PATH)):
        return None
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(ckpt["classes"]))
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return {"model": m, "classes": ckpt["classes"], "size": ckpt.get("img_size", 224)}
    except Exception as e:
        st.error(f"model.pt 를 불러오지 못했습니다 (임시값으로 동작): {e}")
        return None


def predict_image(img_rgb):
    """반환 {클래스코드: 확률}. 모델이 없으면 임시 난수."""
    bundle = load_model()
    if bundle is None:
        rng = np.random.default_rng(int(img_rgb.mean()))
        return dict(zip(CLASSES.keys(), rng.dirichlet(np.ones(len(CLASSES)))))
    tf = transforms.Compose([
        transforms.Resize((bundle["size"], bundle["size"])), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = tf(Image.fromarray(img_rgb)).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(bundle["model"](x), dim=1)[0].numpy()
    return dict(zip(bundle["classes"], p))

# ==================================================================
# 3. 문진 보정
# ==================================================================
def collect_selected_choices(selected):
    """선택된 문진만 수집합니다. 미응답(None)이나 비정상 값은 빈 응답으로 처리합니다."""
    if not isinstance(selected, dict):
        selected = {}

    out = []
    for sec in SECTIONS:
        for q in sec["questions"]:
            raw_value = selected.get(q["id"])

            if raw_value is None:
                labels = set()
            elif isinstance(raw_value, str):
                labels = {raw_value}
            elif isinstance(raw_value, (list, tuple, set)):
                labels = {value for value in raw_value if isinstance(value, str)}
            else:
                labels = set()

            for choice in q["choices"]:
                label = choice.get("label")
                if isinstance(label, str) and label in labels:
                    out.append((q, choice))
    return out


def adjust_with_checklist(probs, selected, health_selected=None):
    """문항별 최고 가중치만 반영하고, 건강 상태 근거는 질환별 1회만 추가합니다."""
    S = {c: 0.0 for c in probs}
    reasons = []
    by_q = {}
    for q, ch in collect_selected_choices(selected):
        by_q.setdefault(q["id"], (q, []))[1].append(ch)

    # 일반 문진: 같은 문항 안에서는 질환별 가장 높은 가중치 1개만 반영
    for q, chs in by_q.values():
        best = {}
        for ch in chs:
            for d in ch["diseases"]:
                if d in S and ch["weight"] > best.get(d, (0, None))[0]:
                    best[d] = (ch["weight"], ch)
        for d, (w, ch) in best.items():
            S[d] += w
            reasons.append(f"[{q['item']}] {ch['label']} (가중치 {w:.2f}) → {CLASSES[d]}")

    # 건강 상태: 관련 항목을 여러 개 선택해도 TC·SD에 각각 0.25를 한 번만 반영
    if health_selected is None:
        health_values = []
    elif isinstance(health_selected, str):
        health_values = [health_selected]
    elif isinstance(health_selected, (list, tuple, set)):
        health_values = [item for item in health_selected if isinstance(item, str)]
    else:
        health_values = []

    selected_health_evidence = [
        item for item in health_values if item in HEALTH_WEIGHTED_ITEMS
    ]
    if selected_health_evidence:
        for d in HEALTH_WEIGHT_DISEASES:
            if d in S:
                S[d] += HEALTH_WEIGHT
                reasons.append(
                    f"[건강 상태] {', '.join(selected_health_evidence)} "
                    f"(가중치 {HEALTH_WEIGHT:.2f}) → {CLASSES[d]}"
                )

    mult = {c: min(1 + BETA * S[c], MAX_BOOST) for c in probs}
    adj = {c: probs[c] * mult[c] for c in probs}
    s = sum(adj.values())
    return {c: v / s for c, v in adj.items()}, reasons, S, mult

# ==================================================================
# UI
# ==================================================================
st.set_page_config(page_title="발진성 피부 질환 감별", page_icon="🩺", layout="wide")
st.title("🩺 발진성 피부 질환 감별 시스템")
st.caption("병변 추출 및 AI 분류 + 피부 증상 문진 · 건강 상태에 따른 주의사항 안내를 제공하는 참고용 보조 도구입니다.")

bundle = load_model()
if bundle is None:
    st.info("분류 모델(model.pt)이 연결되지 않아 영상 확률은 **임시값**입니다.")
if not HAS_CV2:
    st.warning("opencv 가 없어 보정/병변 추출이 비활성화됩니다.")

with st.sidebar:
    st.header("업로드 사진 보정")
    use_clahe = st.checkbox("히스토그램 평활화(CLAHE)", True)
    gamma = st.slider("감마(밝기) 보정", 0.5, 2.0, 1.0, 0.1)
    denoise = st.checkbox("Median 노이즈 제거", True)
    st.header("병변 추출")
    seg_space = st.selectbox(
        "붉은기 계산 색공간",
        ["LAB", "HSV"],
        help="LAB: 병변이 주변 피부보다 붉게 도드라져 보일 때 사용해 보세요. \n"
             "HSV: 병변의 색과 색의 정도가 주변 피부와 다르게 보일 때 사용해 보세요."
    )
    st.divider()
    st.markdown("**촬영 가이드**\n- 자연광, 그림자 없이\n- 병변이 화면 중앙, 10~20cm 거리\n- 같은 조건에서 정상 피부도 촬영(선택)")


# ==================================================================
# 단계별 페이지 이동
# ==================================================================
if "current_page" not in st.session_state:
    st.session_state.current_page = 1

def go_to_page(page):
    st.session_state.current_page = page

page = st.session_state.current_page
st.progress(page / 3)
st.caption(f"진행 단계: {page} / 3")

if page == 1:
    st.subheader("① 사진 업로드")
    c1, c2 = st.columns(2)
    lesion_file = c1.file_uploader(
        "병변 피부 사진 (필수)", type=["jpg", "jpeg", "png"], key="lesion"
    )
    normal_file = c2.file_uploader(
        "같은 조건의 정상 피부 사진 (선택)", type=["jpg", "jpeg", "png"], key="normal"
    )

    if lesion_file is not None:
        st.session_state["lesion_image"] = np.array(
            Image.open(lesion_file).convert("RGB")
        )
    if normal_file is not None:
        st.session_state["normal_image"] = np.array(
            Image.open(normal_file).convert("RGB")
        )

    saved_lesion = st.session_state.get("lesion_image")
    saved_normal = st.session_state.get("normal_image")
    if saved_lesion is not None:
        c1.image(saved_lesion, caption="병변 사진", use_container_width=True)
    if saved_normal is not None:
        c2.image(saved_normal, caption="정상 피부 사진", use_container_width=True)

    st.divider()
    _, next_col = st.columns([5, 1])
    next_col.button(
        "다음 →", type="primary", use_container_width=True,
        disabled=saved_lesion is None,
        on_click=go_to_page, args=(2,)
    )

elif page == 2:
    st.subheader("② 문진 체크리스트")
    st.caption(
        "해당하는 선택지를 골라 주세요. 선택하지 않은 문항은 무시됩니다. "
        "가려움·수면 등 질환을 가르지 못하는 문항은 참고 정보로만 기록됩니다."
    )
    for si, sec in enumerate(SECTIONS):
        with st.expander(sec["name"], expanded=(si == 0)):
            for q in sec["questions"]:
                labels = [c["label"] for c in q["choices"]]
                if q["multi"]:
                    st.multiselect(
                        q["text"] + "  (복수 선택)", labels, key="q_" + q["id"]
                    )
                else:
                    st.radio(
                        q["text"], labels, index=None, key="q_" + q["id"]
                    )

    st.subheader("건강 상태 및 병력")
    st.caption(
        "선택한 건강 상태에 따라 관련 주의사항을 표시하며, 일부 항목은 문진 보정 점수에도 참고 정보로 반영됩니다. "
        "이 가중치는 임상적으로 검증된 진단 기준이 아닌 실험적 설정입니다."
    )
    health_options = list(HEALTH_ALERTS.keys())
    st.multiselect(
        "해당하는 건강 상태를 선택해 주세요",
        health_options,
        key="health_status_checklist"
    )
    st.caption(
        "당뇨병·면역저하 또는 면역억제 치료·장기간 경구 스테로이드 복용은 "
        "체부백선(TC)과 지루성 피부염(SD)의 문진 점수에 각각 0.25를 더합니다. "
        "여러 항목을 선택해도 중복 가산하지 않습니다."
    )
    st.caption("선택 사항이며, 해당 사항이 없다면 비워 두셔도 됩니다.")

    # 페이지를 이동해도 선택한 문진 응답은 session_state에 보존됩니다.
    selected = {}
    for sec in SECTIONS:
        for q in sec["questions"]:
            value = st.session_state.get("q_" + q["id"])
            if q["multi"]:
                selected[q["id"]] = value if isinstance(value, list) else ([value] if value else [])
            else:
                selected[q["id"]] = [value] if value else []

    st.divider()
    # 다음은 왼쪽, 이전은 요청한 위치인 오른쪽 맨 아래에 배치합니다.
    next_col, back_col = st.columns(2)
    next_col.button(
        "다음 →", type="primary", use_container_width=True,
        on_click=go_to_page, args=(3,)
    )
    back_col.button(
        "← 이전", use_container_width=True,
        on_click=go_to_page, args=(1,)
    )

elif page == 3:
    st.subheader("③ 분석 결과")

    # 결과가 길어져도 바로 이전 단계로 이동할 수 있도록 상단에 이동 버튼을 둡니다.
    nav_back_col, nav_photo_col = st.columns(2)
    nav_back_col.button(
        "← ② 문진 수정", use_container_width=True,
        on_click=go_to_page, args=(2,), key="page3_back_top"
    )
    nav_photo_col.button(
        "← ① 사진 다시 선택", use_container_width=True,
        on_click=go_to_page, args=(1,), key="page3_photo_top"
    )

    # 문진 응답은 페이지 이동 후에도 session_state에서 다시 불러옵니다.
    selected = {}
    for sec in SECTIONS:
        for q in sec["questions"]:
            value = st.session_state.get("q_" + q["id"])
            if q["multi"]:
                selected[q["id"]] = value if isinstance(value, list) else ([value] if value else [])
            else:
                selected[q["id"]] = [value] if value else []
    health_selected = st.session_state.get("health_status_checklist", [])

    img = st.session_state.get("lesion_image")
    normal = st.session_state.get("normal_image")

    if img is None:
        st.warning("먼저 ① 사진 업로드 단계에서 병변 사진을 업로드해 주세요.")
    else:
        if st.button("분석하기", type="primary"):
            proc = preprocess(img, use_clahe, gamma, denoise)
            normal_proc = preprocess(normal, use_clahe, gamma, denoise) if normal is not None else None
            mask, metrics = segment_lesion(proc, normal_proc, seg_space)

            c1, c2, c3 = st.columns(3)
            c1.image(img, caption="원본", use_container_width=True)
            c2.image(proc, caption="모델 입력(보정 후)", use_container_width=True)
            c3.image(overlay(proc, mask), caption=f"병변 추출(초록, {seg_space} 기준)", use_container_width=True)
            probs = predict_image(proc)
            adj, reasons, S, mult = adjust_with_checklist(probs, selected, health_selected)

            st.subheader("감별 후보")
            ranked = sorted(adj.items(), key=lambda x: -x[1])
            for code, p in ranked[:3]:
                st.write(f"**{CLASSES[code]}**  —  {p*100:.1f}%")
                st.progress(float(p))

            top = ranked[0]
            margin = ranked[0][1] - ranked[1][1]
            if top[1] < LOW_CONF_TOP or margin < LOW_CONF_MARGIN:
                st.error("⚠️ 결과의 확신도가 낮습니다. 상위 후보 간 차이가 작거나 최고 확률이 낮아 "
                         "이 결과만으로 판단하기 어렵습니다. 의료진 진료를 권장합니다.")
            st.info(f"가장 가능성이 높은 후보는 **{CLASSES[top[0]]}** 입니다. "
                    f"{CLASSES[ranked[1][0]]}와(과) 감별이 필요할 수 있습니다.")

            with st.expander("판단 근거 / 추가 확인 정보", expanded=True):
                st.markdown("**문진 보정 근거**")
                for r in reasons or ["선택된 문진 항목 없음 → 영상 결과만 사용"]:
                    st.write("- " + r)
                st.markdown("**영상만 vs 영상+문진**")
                st.bar_chart(pd.DataFrame({"영상만": [probs[c] for c in CLASSES], "영상+문진": [adj[c] for c in CLASSES]},
                                          index=[CLASSES[c] for c in CLASSES]))
                st.markdown("**문진 점수 요약** (질환별 문진 점수 S → 확률 배수)")
                st.table(pd.DataFrame({"문진 점수 S": [round(S[c], 2) for c in CLASSES],
                                       "확률 배수": [round(mult[c], 2) for c in CLASSES]},
                                      index=[CLASSES[c] for c in CLASSES]))

                picked = collect_selected_choices(selected)
                nonspec = [(q, ch) for q, ch in picked if not ch["diseases"] and ch["weight"] > 0]
                if nonspec:
                    st.markdown("**질환을 가르지 못해 확률에 미반영된 응답 (참고 정보)**")
                    for q, ch in nonspec:
                        st.write(f"- [{q['item']}] {ch['label']}")
                if health_selected:
                    st.markdown("**건강 상태에 따른 주의사항**")
                    for item in health_selected:
                        st.warning(f"**{item}**: {HEALTH_ALERTS[item]}")
                for q, ch in picked:
                    if ch["code"] in ALERT_CODES:
                        st.warning(ALERT_CODES[ch["code"]])

            st.warning("본 결과는 진단이 아니며, 증상이 지속·악화되면 의료진의 진료를 받으세요.")
            st.markdown("💗 **더 많은 정보를 공유하고 싶다면 챗지피티를 이용해보세용~!**")
            st.markdown("[ChatGPT 이용하기](https://chatgpt.com/)")

            # 상세 수치와 채널 이미지는 분석 결과의 가장 아래에서 선택적으로 확인
            with st.expander("상세 이미지 분석"):
                if metrics:
                    st.subheader("병변 정량 지표")
                    st.table(metrics)

                if HAS_CV2:
                    hsv_stats = hsv_lesion_stats(proc, mask, normal_proc)
                    if hsv_stats:
                        st.subheader("병변 색상 분석 (HSV)")
                        st.table(hsv_stats)
                        st.caption(
                            "H: 색조(0°=빨강), S: 채도(선명도), V: 명도. "
                            "Δ는 병변과 정상 피부의 차이입니다. "
                            "참고 정보이며 분류 점수에는 반영되지 않습니다."
                        )

                    st.markdown("**HSV 채널 이미지**")
                    hh, ss, vv = to_hsv(proc)
                    k1, k2, k3 = st.columns(3)
                    k1.image(
                        (hh / 360.0 * 255).astype("uint8"),
                        caption="H (색조)", use_container_width=True, clamp=True
                    )
                    k2.image(
                        (ss * 255).astype("uint8"),
                        caption="S (채도)", use_container_width=True, clamp=True
                    )
                    k3.image(
                        (vv * 255).astype("uint8"),
                        caption="V (명도)", use_container_width=True, clamp=True
                    )

    st.divider()
    bottom_back_col, bottom_photo_col = st.columns(2)
    bottom_back_col.button(
        "← ② 문진 수정", use_container_width=True,
        on_click=go_to_page, args=(2,), key="page3_back_bottom"
    )
    bottom_photo_col.button(
        "← ① 사진 다시 선택", use_container_width=True,
        on_click=go_to_page, args=(1,), key="page3_photo_bottom"
    )
