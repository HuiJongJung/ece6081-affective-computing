# -*- coding: utf-8 -*-
"""실험 결과 덱: 기준 모델(M0)과 제안 모델(M2)을 공통 실험과 RQ1 ~ RQ4에서 나란히 비교한다.

실험 계획 덱(docs/experiment_plan.pptx)의 서식을 그대로 쓰고 슬라이드만 새로 만든다.
표 값은 results/(M2 · 공통 실험)와 results/baseline_m0/(M0의 RQ)의 CSV에서 읽는다.
답 · 해석 문장 안의 수치는 2026-11-30 결과를 옮겨 적은 것이므로, 결과가 바뀌면 문장도 고쳐야 한다.

사용: python scripts/make_result_deck.py [--plan ...] [--results results] [--baseline results/baseline_m0] [--out docs/experiment_results.pptx]
필요: python-pptx
"""
import argparse
import copy
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--plan', default=str(ROOT / 'docs' / 'experiment_plan.pptx'))
ap.add_argument('--results', default=str(ROOT / 'results'))
ap.add_argument('--baseline', default=str(ROOT / 'results' / 'baseline_m0'))
ap.add_argument('--out', default=str(ROOT / 'docs' / 'experiment_results.pptx'))
A = ap.parse_args()

BLACK = RGBColor(0, 0, 0)
X0, W_FULL = 548640, 11091672
Y_BODY = 1280160
C = PP_ALIGN.CENTER
L = PP_ALIGN.LEFT

P = Presentation(A.plan)
slides = list(P.slides)
title_slide = slides[0]
slnum_el = copy.deepcopy([s for s in slides[1].shapes if s.name.startswith('Slide Number')][0]._element)

sldIdLst = P.slides._sldIdLst
for sldId in list(sldIdLst)[1:]:
    P.part.drop_rel(sldId.get(qn('r:id')))
    sldIdLst.remove(sldId)

L_CONTENT = [l for l in P.slide_layouts if l.name == 'CONTENT'][0]
for sh in L_CONTENT.shapes:
    if sh.has_text_frame and '프로젝트 실험 계획' in sh.text_frame.text:
        r = sh.text_frame.paragraphs[0].runs[0]
        r.text = r.text.replace('프로젝트 실험 계획', '프로젝트 실험 결과')
        for extra in sh.text_frame.paragraphs[0].runs[1:]:
            extra._r.getparent().remove(extra._r)


def replace_text(shape, lines):
    for p, new in zip(shape.text_frame.paragraphs, lines):
        p.runs[0].text = new
        for extra in p.runs[1:]:
            p._p.remove(extra._r)


for sh in title_slide.shapes:
    if sh.name == 'Text 0':
        replace_text(sh, ['ECE6081 감성컴퓨팅 프로젝트', '실험 결과 — 기준 모델 vs 제안 모델'])
    elif sh.name == 'Text 1':
        replace_text(sh, ['WESAD 손목 EDA·BVP 융합 스트레스 분류', '공통 실험 + RQ1 ~ RQ4 · LOSO 15-fold · 15명'])


# ---------- 도우미 ----------
def new_slide(title):
    s = P.slides.add_slide(L_CONTENT)
    tp = [ph for ph in s.placeholders if ph.placeholder_format.idx == 100][0]
    tp.text_frame.text = title
    r = tp.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb = Pt(25), True, BLACK
    s.shapes._spTree.append(copy.deepcopy(slnum_el))
    return s


def _border(tcPr, tag):
    ln = etree.SubElement(tcPr, qn(tag), w='9525', cap='flat', cmpd='sng', algn='ctr')
    sf = etree.SubElement(ln, qn('a:solidFill'))
    etree.SubElement(sf, qn('a:srgbClr'), val='8C8C8C')
    etree.SubElement(ln, qn('a:prstDash'), val='solid')


def add_table(slide, rows, x, y, col_w, row_h=221000, size=10, head_rows=1, bold_rows=(), align=None, merges=()):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Emu(x), Emu(y), Emu(sum(col_w)), Emu(row_h * nr))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for k in list(tblPr.attrib):
        del tblPr.attrib[k]
    for ch in list(tblPr):
        tblPr.remove(ch)
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Emu(w)
    for i in range(nr):
        tbl.rows[i].height = Emu(row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.margin_top = c.margin_bottom = 0
            c.margin_left = c.margin_right = Emu(45720)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            for k, line in enumerate(str(rows[i][j]).split('\n')):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = align[j] if align else C
                r = p.add_run()
                r.text = line
                r.font.size = Pt(size)
                r.font.color.rgb = BLACK
                r.font.bold = (i < head_rows) or j == 0 or (i in bold_rows)
            tcPr = c._tc.get_or_add_tcPr()
            for ch in list(tcPr):
                tcPr.remove(ch)
            for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
                _border(tcPr, tag)
            sf = etree.SubElement(tcPr, qn('a:solidFill'))
            etree.SubElement(sf, qn('a:srgbClr'), val='E6E6E6' if i < head_rows else 'FFFFFF')
    for (r0, c0, r1, c1) in merges:
        tbl.cell(r0, c0).merge(tbl.cell(r1, c1))
    return tbl


def add_text(slide, x, y, w, h, paras, size=12):
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = tb.text_frame
    tf.word_wrap = True
    bp = tf._txBody.find(qn('a:bodyPr'))
    for k in ('lIns', 'tIns', 'rIns', 'bIns'):
        bp.set(k, '38100')
    for i, item in enumerate(paras):
        head, body = item if isinstance(item, tuple) else ('', item)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set('marL', '228600'); pPr.set('indent', '-228600')
        etree.SubElement(pPr, qn('a:buSzPct'), val='100000')
        etree.SubElement(pPr, qn('a:buChar'), char='–')
        p.space_after = Pt(4)
        for txt, b in ((head, True), (body, False)):
            if txt:
                r = p.add_run()
                r.text = txt
                r.font.size, r.font.bold, r.font.color.rgb = Pt(size), b, BLACK


def answer_box(slide, text, y=Y_BODY, h=420000, size=13.5, label='답'):
    lw = 786384
    b = slide.shapes.add_textbox(Emu(X0), Emu(y), Emu(lw), Emu(h))
    b.fill.solid(); b.fill.fore_color.rgb = RGBColor(0xE6, 0xE6, 0xE6)
    b.line.color.rgb = BLACK; b.line.width = Pt(1)
    tf = b.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = C
    r = p.add_run(); r.text = label
    r.font.size, r.font.bold, r.font.color.rgb = Pt(13), True, BLACK
    t = slide.shapes.add_textbox(Emu(X0 + lw + 137160), Emu(y), Emu(W_FULL - lw - 137160), Emu(h))
    tf = t.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = tf._txBody.find(qn('a:bodyPr'))
    for k in ('lIns', 'tIns', 'rIns', 'bIns'):
        bp.set(k, '0')
    r = tf.paragraphs[0].add_run(); r.text = text
    r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, BLACK


def f3(v):
    return f'{float(v):.3f}'


def nz(v):
    return '—' if pd.isna(v) else f3(v)


# ---------- 값 읽기 ----------
R, B = A.results, A.baseline
T1 = pd.read_csv(f'{R}/tables/table1_common.csv')
T = {m: {k: pd.read_csv(f'{d}/tables/{k}.csv') for k in ('table2_rq1', 'table3_rq2', 'table4_rq3', 'table5_rq4')}
     for m, d in (('M0', B), ('M2', R))}
for m in T:
    assert len(T[m]['table2_rq1']) == 17 and len(T[m]['table4_rq3']) == 17, m
COND_KO = {'eda': 'EDA', 'bvp': 'BVP', 'feature_fusion': '특징 융합', 'prediction_fusion': '예측 융합'}
SUBJ = list(T['M2']['table2_rq1'].subject[:15])
assert SUBJ == list(T['M0']['table2_rq1'].subject[:15])


def iw(cell):
    """'vs EDA 11 / 4, vs BVP 5 / 10' -> '11/4 · 5/10'"""
    import re
    m = re.fullmatch(r'vs EDA (\d+) / (\d+), vs BVP (\d+) / (\d+)', cell)
    return f'{m[1]}/{m[2]} · {m[3]}/{m[4]}'


FD = pd.read_csv(f'{R}/scores/fusion_diff.csv')     # 모델 · 참가자별 융합 − 단일 (M0 · M1 · M2)
DIFF = ['feature_fusion_minus_eda', 'feature_fusion_minus_bvp', 'prediction_fusion_minus_eda', 'prediction_fusion_minus_bvp']


def sg(v):
    return f'{float(v):+.3f}'.replace('-', '−')


# ---------- 과제 목표 ----------
s = new_slide('과제 목표')
answer_box(s, 'EDA와 BVP를 결합하면 처음 보는 참가자의 스트레스 분류가 좋아지는가? 그 이득은 누구에게, 어떤 조건에서 나타나는가?',
           h=640080, size=14, label='질문')
rows = [['과제가 요구하는 것', '이 덱에서 보는 곳'],
        ['융합이 단일 신호보다 분류를 개선하는가', '공통 실험 · 모델 효과와 융합 효과'],
        ['이득은 누구에게 나타나는가 (참가자별 개선 · 악화)', 'RQ1 · 참가자별 융합 효과'],
        ['어떤 조건에서 나타나는가 (신호 품질, 융합 가중치)', 'RQ2 · RQ3'],
        ['이득이 융합 때문인가, 모델이 둘이라서인가', 'RQ4'],
        ['기준 모델과 다른 개선 요소를 가진 모델(Advanced Model)을 만들고 그 효과를 검증', '모델 효과와 융합 효과 (M0 · M1 · M2)']]
add_table(s, rows, X0, Y_BODY + 800000, [6400800, 4690872], row_h=480000, size=12, align=[L, L])
add_text(s, X0, Y_BODY + 800000 + 480000 * 6 + 150000, W_FULL, 600000, [
    '안내서 기준: 성능 순위보다 공정한 비교와 해석을 본다. 융합 이득이 없어도 근거를 들어 설명하면 된다.'], size=12)

# ---------- 2장: 과제와 평가 방법 ----------
s = new_slide('과제와 평가 방법')
rows = [['항목', '내용'],
        ['과제', '손목 생체신호로 60초 구간이 스트레스 조건인지 분류 (Stress = 1 / Baseline · Amusement = 0)'],
        ['데이터', 'WESAD 공개 데이터, 참가자 15명. 손목 EDA(피부 전도, 4 Hz)와 BVP(혈류 맥파, 64 Hz)만 사용'],
        ['구간', '60초씩 겹치지 않게 자름. 조건이 하나인 구간만 사용 → 513개 (Baseline 282 · Amusement 79 · Stress 152)'],
        ['평가', 'LOSO: 1명을 빼고 14명으로 학습 → 뺀 1명으로 평가, 15명 모두 반복. 처음 보는 사람에 대한 성능'],
        ['지표', 'Macro-F1 (두 클래스 F1의 평균, 1이 최고 · 0.5 근처는 찍기 수준). 참가자별로 구해 15명 평균 ± 표준편차'],
        ['비교 조건', 'EDA만 · BVP만 · 특징 융합(두 신호의 특징을 이어 붙여 분류기 하나) · 예측 융합(두 신호 모델의 확률을 0.5 : 0.5로 평균)'],
        ['오류 표', 'Baseline 오탐 · Amusement 오탐 = 스트레스 아닌데 스트레스로 판정 / Stress 누락 = 스트레스를 놓침 (n / 구간 수)']]
add_table(s, rows, X0, Y_BODY, [1463040, 9628632], row_h=520000, size=11.5, align=[C, L])

# ---------- 3장: 모델 ----------
s = new_slide('비교한 모델 — M0 · M1 · M2')
rows = [['모델', '신호 → 표현', '분류기 · 학습', '역할'],
        ['M0\n기준 모델', '사람이 정한 특징\nEDA 11개 (수준 · 기울기 · 피부전도 반응 수 등)\nBVP 9개 (심박 · 심박 변이 등)', '로지스틱 회귀\n(C = 1, 클래스 균형, 설정 고정)', '과제에서 준 기준선'],
        ['M1\n딥러닝 지도학습', '원신호 → 1D-ResNet 인코더\n→ 신호마다 128차원 표현', 'Linear\n인코더와 함께 라벨로 학습', 'M2와 구조가 같고 사전학습만 없음\n(사전학습 효과를 재는 대조군)'],
        ['M2\n제안 모델', '원신호 → 같은 1D-ResNet 인코더\n먼저 라벨 없이 사전학습: EDA 표현으로 BVP 표현을\n예측하고 그 반대도 (교차 모달 JEPA)', '인코더는 고정하고\nLinear만 라벨로 학습', '제안한 개선 요소\n(라벨 없는 사전학습)']]
add_table(s, rows, X0, Y_BODY, [1554480, 4206240, 2651760, 2679192], row_h=900000, size=11, align=[C, L, L, L])
s.shapes[-1].table.rows[0].height = Emu(400000)
add_text(s, X0, Y_BODY + 400000 + 900000 * 3 + 150000, W_FULL, 1000000, [
    '특징 융합 위치: M0 = 두 신호 특징 20개를 이어 붙임, M1 · M2 = 두 신호의 128차원 표현을 이어 붙여 Linear 하나.',
    '세 모델 모두 같은 구간 · 같은 참가자 분할로 평가한다.'], size=12)

# ---------- 4장: 연구 질문 ----------
s = new_slide('연구 질문과 실험 방법')
rows = [['RQ', '질문', '실험 방법'],
        ['RQ1', '융합은 모든 참가자에게 이득인가', '참가자별로 융합 vs 단일 신호 F1 비교. 두 신호 모델이 같이 틀린 정도(오류 중복)와 이득의 관계'],
        ['RQ2', 'BVP 품질이 낮아지면 어떻게 되는가', '평가할 때만 BVP 원신호에 잡음 (SNR 10 dB 약 · 0 dB 강), 재학습 없이 다시 예측'],
        ['RQ3', '0.5 : 0.5 가중치는 타당한가', 'EDA 가중치 w를 0 ~ 1에서 학습 참가자 14명 안 교차검증으로 골라(w*) 0.5와 비교'],
        ['RQ4', '융합 이득은 단순 앙상블 효과인가', '같은 종류 모델을 하나 더 학습해 EDA + EDA · BVP + BVP · EDA + BVP 비교 (불일치율 = 두 모델 판정이 다른 구간 비율)']]
add_table(s, rows, X0, Y_BODY, [868680, 3474720, 6748272], row_h=620000, size=11.5, align=[C, L, L])
add_text(s, X0, Y_BODY + 620000 * 5 + 150000, W_FULL, 1200000, [
    'RQ1 ~ RQ4는 기준 모델 M0와 제안 모델 M2로 수행 (M1은 공통 실험만).',
    'RQ4의 두 번째 모델: M2 = 다른 seed, M0 = 학습 참가자를 다시 뽑아 학습 (로지스틱 회귀는 seed만 바꾸면 같은 모델).',
    '설정은 결과를 보기 전에 정한 기본값 그대로 사용.'], size=12)

# ---------- 5장: 요약 ----------
s = new_slide('과제 목표에 대한 답')
rows = [['질문', '답', '근거'],
        ['융합이 분류를 개선하는가', 'EDA 단독보다는 크게 좋아지지만, BVP 단독보다는 아니다', '예측 융합 − BVP 평균: M0 −0.005, M2 −0.100\n예측 융합 − EDA: M0 +0.132, M2 +0.210'],
        ['누구에게 이득인가', 'EDA가 BVP만큼 잘 맞는 참가자', '이득과 (EDA − BVP) 순위상관 M0 0.64, M2 0.80\n두 모델 모두 이득: S9 · S10 · S14 · S16'],
        ['어떤 조건에서', 'BVP가 손상됐을 때. EDA가 약하면 가중치를 BVP 쪽으로', 'BVP 10 dB에서 예측 융합 > BVP: M0 11명, M2 8명\nM2 가중치 조정 0.725 → 0.804'],
        ['융합 때문인가, 모델 수 때문인가', '두 모델을 합친 것 이상의 이득은 없다', 'M0 EDA + BVP 0.873 ≈ BVP + BVP 0.872\nM2 EDA + BVP 0.725 < BVP + BVP 0.832'],
        ['제안 모델(M2)의 개선 효과', '확인되지 않음. 네 조건 모두 M0 · M1보다 낮다', '사전학습 효과 (M2 − M1): −0.008 ~ −0.140']]
add_table(s, rows, X0, Y_BODY, [2468880, 3931920, 4690872], row_h=640080, size=11, align=[L, L, L])
add_text(s, X0, Y_BODY + 640080 * 6 + 150000, W_FULL, 700000, [
    ('결론 — ', '깨끗한 손목 신호에서는 BVP 하나로 충분하다. 융합은 BVP가 나빠질 때와 EDA가 강한 참가자에게서만 이득이다.')], size=12.5)


# ---------- 4장: 공통 실험 ----------
s = new_slide('공통 실험 — 모델 3종 × 조건 4종')
rows = [['모델', '조건', 'Macro-F1\n(평균 ± SD)', 'Baseline 오탐\nn / N (%)', 'Amusement 오탐\nn / N (%)', 'Stress 누락\nn / N (%)']]
for _, r in T1.iterrows():
    rows.append([r['model'], COND_KO[r['condition']]] + [r.iloc[k] for k in range(2, 6)])
for i in range(1, len(rows)):
    if (i - 1) % 4:
        rows[i][0] = ''
tbl = add_table(s, rows, X0, Y_BODY, [594360, 868680, 1143000, 1143000, 1188720, 1143000], row_h=290000, size=10,
                merges=[(1, 0, 4, 0), (5, 0, 8, 0), (9, 0, 12, 0)])
tbl.rows[0].height = Emu(420000)
RX = X0 + 6080760 + 274320
add_text(s, RX, Y_BODY, X0 + W_FULL - RX, 3000000, [
    'M0 > M1 > M2: 네 조건 모두 같은 순서.',
    '세 모델 모두 융합이 BVP 단독을 넘지 못함.',
    'M2 EDA는 Stress 누락 47.4%로 가장 많이 틀림.'], size=13)

# ---------- 모델 효과와 융합 효과 ----------
s = new_slide('모델 효과와 융합 효과 구분')
answer_box(s, '모델을 바꾼 효과는 모두 음수다. 융합 효과는 EDA 대비 +, BVP 대비 0 이하다.')
mean = {(r['model'], r['condition']): float(r.iloc[2].split(' ± ')[0]) for _, r in T1.iterrows()}
rows = [['조건', 'M0', 'M1', 'M2', 'M1 − M0\n(딥러닝 표현)', 'M2 − M1\n(사전학습)']]
for c in ['eda', 'bvp', 'feature_fusion', 'prediction_fusion']:
    a, b, d = mean[('M0', c)], mean[('M1', c)], mean[('M2', c)]
    rows.append([COND_KO[c], f3(a), f3(b), f3(d), sg(b - a), sg(d - b)])
add_table(s, rows, X0, Y_BODY + 600000, [1280160, 914400, 914400, 914400, 1188720, 1188720], row_h=380000, size=11)
s.shapes[-1].table.rows[0].height = Emu(480000)
X2 = X0 + 6400800 + 320040
rows = [['모델', '특징 융합\n− EDA', '특징 융합\n− BVP', '예측 융합\n− EDA', '예측 융합\n− BVP']]
for m in ('m0', 'm1', 'm2'):
    g = FD[FD.model == m][DIFF].mean()
    rows.append([m.upper()] + [sg(g[k]) for k in DIFF])
add_table(s, rows, X2, Y_BODY + 600000, [640080] + [914400] * 4, row_h=380000, size=11)
s.shapes[-1].table.rows[0].height = Emu(480000)
add_text(s, X0, Y_BODY + 600000 + 480000 + 380000 * 4 + 250000, W_FULL, 900000, [
    '왼쪽: 모델 효과 (같은 조건에서 모델만 바꿈). 오른쪽: 융합 효과 (같은 모델에서 융합 − 단일, 15명 평균).'], size=12)

# ---------- 참가자별 융합 효과 ----------
s = new_slide('참가자별 융합 효과 — EDA 대비 · BVP 대비')
answer_box(s, '두 모델 모두 EDA 대비로는 대부분 +, BVP 대비로는 참가자마다 갈린다.')
rows = [['참가자', 'M0 (기준)', '', '', '', 'M2 (제안)', '', '', ''],
        [''] + ['특징 융합\n− EDA', '특징 융합\n− BVP', '예측 융합\n− EDA', '예측 융합\n− BVP'] * 2]
g0 = FD[FD.model == 'm0'].set_index('subject')
g2 = FD[FD.model == 'm2'].set_index('subject')
for sj in SUBJ:
    rows.append([sj] + [sg(g0.loc[sj, k]) for k in DIFF] + [sg(g2.loc[sj, k]) for k in DIFF])
rows.append(['평균'] + [sg(g0[k].mean()) for k in DIFF] + [sg(g2[k].mean()) for k in DIFF])
rows.append(['+ / − (명)'] + [f'{(g0[k] > 0).sum()} / {(g0[k] < 0).sum()}' for k in DIFF]
            + [f'{(g2[k] > 0).sum()} / {(g2[k] < 0).sum()}' for k in DIFF])
tbl = add_table(s, rows, X0, Y_BODY + 520000, [1005840] + [1260729] * 8, row_h=195000, size=9, head_rows=2,
                merges=[(0, 0, 1, 0), (0, 1, 0, 4), (0, 5, 0, 8)])
tbl.rows[1].height = Emu(330000)

# ---------- 5장: RQ1 ----------
s = new_slide('RQ1 — 융합은 모든 참가자에게 이득인가')
answer_box(s, '아니다. 두 모델 모두 BVP 단독보다 나빠지는 참가자가 있다 (M0 5명, M2 8명).')
hdr2 = [''] +['EDA', 'BVP', '특징 융합', '예측 융합'] * 2
rows = [['참가자', 'M0 (기준)', '', '', '', 'M2 (제안)', '', '', ''], hdr2]
d0 = T['M0']['table2_rq1'].set_index('subject')
d2 = T['M2']['table2_rq1'].set_index('subject')
cols = ['eda', 'bvp', 'feature_fusion', 'prediction_fusion']
for sj in SUBJ:
    rows.append([sj] + [f3(d0.loc[sj, c]) for c in cols] + [f3(d2.loc[sj, c]) for c in cols])
rows.append(['평균'] + [d0.loc['mean ± SD', c].split(' ± ')[0] for c in cols] + [d2.loc['mean ± SD', c].split(' ± ')[0] for c in cols])
rows.append(['개선/악화', '—', '—', iw(d0.loc['improved / worse', 'feature_fusion']), iw(d0.loc['improved / worse', 'prediction_fusion']),
             '—', '—', iw(d2.loc['improved / worse', 'feature_fusion']), iw(d2.loc['improved / worse', 'prediction_fusion'])])
add_table(s, rows, X0, Y_BODY + 520000, [1005840] + [868680] * 8, row_h=200000, size=9, head_rows=2,
          merges=[(0, 0, 1, 0), (0, 1, 0, 4), (0, 5, 0, 8)])
add_text(s, X0 + 1005840 + 868680 * 8 + 182880, Y_BODY + 520000, X0 + W_FULL - (X0 + 1005840 + 868680 * 8 + 182880), 3600000, [
    '개선/악화 = EDA 대비 · BVP 대비 (명)',
    '두 단일보다 모두 나은 참가자: M0 6명, M2 4명',
    '이득은 오류 중복과 무관하고, EDA가 BVP만큼 되는 참가자에게서 남'], size=11)

# ---------- 6장: RQ2 ----------
s = new_slide('RQ2 — BVP 품질이 낮아지면 어떻게 되는가')
answer_box(s, '두 모델 모두 융합이 BVP 단독보다 덜 떨어지지만, 강한 잡음(0 dB)에서는 EDA 단독보다 낮아진다.')
rows = [['조건', 'M0 (기준)', '', '', 'M2 (제안)', '', ''],
        ['', '깨끗', '10 dB', '0 dB', '깨끗', '10 dB', '0 dB']]
t0 = T['M0']['table3_rq2'].set_index('condition')
t2 = T['M2']['table3_rq2'].set_index('condition')
for c in cols:
    rows.append([COND_KO[c]] + list(t0.loc[c]) + list(t2.loc[c]))
add_table(s, rows, X0, Y_BODY + 600000, [1554480] + [1589532] * 6, row_h=330000, size=10, head_rows=2,
          merges=[(0, 0, 1, 0), (0, 1, 0, 3), (0, 4, 0, 6)])
add_text(s, X0, Y_BODY + 600000 + 330000 * 6 + 200000, W_FULL, 900000, [
    '10 dB에서 M0 BVP는 0.878 → 0.746, M2 BVP는 0.825 → 0.405: M2 표현이 잡음에 훨씬 약함.',
    '0 dB에서 EDA 단독보다 낮은 참가자 (예측 융합): M0 13명, M2 10명.'], size=12)

# ---------- 7장: RQ3 ----------
s = new_slide('RQ3 — 0.5 : 0.5 가중치는 타당한가')
answer_box(s, 'M0에는 0.5가 충분하고(0.873 → 0.870), EDA가 약한 M2에서만 BVP 쪽 가중이 크게 낫다(0.725 → 0.804).')
q0 = T['M0']['table4_rq3'].set_index('subject')
q2 = T['M2']['table4_rq3'].set_index('subject')
rows = [['참가자', 'M0 (기준)', '', '', 'M2 (제안)', '', ''],
        ['', 'w*', 'F1 (0.5)', 'F1 (w*)', 'w*', 'F1 (0.5)', 'F1 (w*)']]
for sj in SUBJ:
    rows.append([sj, f'{float(q0.loc[sj, "w_star"]):g}', f3(q0.loc[sj, 'f1_equal']), f3(q0.loc[sj, 'f1_wstar']),
                 f'{float(q2.loc[sj, "w_star"]):g}', f3(q2.loc[sj, 'f1_equal']), f3(q2.loc[sj, 'f1_wstar'])])
rows.append(['평균'] + [q0.loc['mean ± SD', c].split(' ± ')[0] for c in ('w_star', 'f1_equal', 'f1_wstar')]
            + [q2.loc['mean ± SD', c].split(' ± ')[0] for c in ('w_star', 'f1_equal', 'f1_wstar')])
rows.append(['개선/악화/동률', '—', '—', q0.loc['improved / worse / tie', 'f1_wstar'], '—', '—', q2.loc['improved / worse / tie', 'f1_wstar']])
add_table(s, rows, X0, Y_BODY + 520000, [1188720] + [960120] * 6, row_h=200000, size=9, head_rows=2,
          merges=[(0, 0, 1, 0), (0, 1, 0, 3), (0, 4, 0, 6)])
RX = X0 + 1188720 + 960120 * 6 + 182880
add_text(s, RX, Y_BODY + 520000, X0 + W_FULL - RX, 3600000, [
    'w = EDA 가중치. 두 모델 모두 w* ≤ 0.5 (BVP 쪽)',
    'w*를 써도 두 모델 모두 BVP 단독(M0 0.878, M2 0.825)보다 낮음'], size=11)

# ---------- 8장: RQ4 ----------
s = new_slide('RQ4 — 융합 이득은 앙상블 효과인가')
answer_box(s, '교차 모달 융합의 추가 이득은 없다. M0는 BVP + BVP와 같고, M2는 BVP + BVP보다 낮다.')
e0 = T['M0']['table5_rq4'].set_index('config')
e2 = T['M2']['table5_rq4'].set_index('config')
rows = [['구성', 'M0 (기준)', '', '', 'M2 (제안)', '', ''],
        ['', 'Macro-F1', '불일치율', 'EDA+BVP가\n나음/나쁨', 'Macro-F1', '불일치율', 'EDA+BVP가\n나음/나쁨']]
for name in e2.index:
    label = 'EDA + BVP (예측 융합)' if name.startswith('EDA + BVP') else name
    rows.append([label] + list(e0.loc[name]) + list(e2.loc[name]))
add_table(s, rows, X0, Y_BODY + 600000, [2011680] + [1513332] * 6, row_h=330000, size=10, head_rows=2,
          bold_rows=(8,), merges=[(0, 0, 1, 0), (0, 1, 0, 3), (0, 4, 0, 6)])
add_text(s, X0, Y_BODY + 600000 + 330000 * 9 + 200000, W_FULL, 900000, [
    '#2 = 두 번째 구성원 (M0 학습 참가자 복원 추출, M2 seed 43). 불일치율 = 두 구성원 예측이 다른 구간 비율.',
    '같은 신호 앙상블의 이득은 작다 (M0 EDA +0.014 · BVP −0.006, M2 EDA +0.008 · BVP +0.007).'], size=11)

# ---------- 9장: 종합 ----------
s = new_slide('종합과 한계')
add_text(s, X0, Y_BODY, W_FULL, 2600000, [
    ('융합이 개선하는가 — ', '평균으로는 BVP 단독을 넘지 못한다 (두 모델 모두).'),
    ('누구에게 — ', 'EDA가 BVP만큼 잘 맞는 참가자에게서만 이득. 오류 중복과는 관계가 없다.'),
    ('어떤 조건에서 — ', 'BVP가 손상되면 융합이 BVP 단독보다 낫다. 다만 강한 잡음에서는 EDA 단독보다 낮다.'),
    ('융합 vs 앙상블 — ', '같은 신호 두 모델을 합친 것보다 나은 점이 없다.'),
    ('제안 모델 — ', 'M2는 네 조건 모두 M0 · M1보다 낮아, 사전학습의 개선 효과는 확인되지 않았다.'),
], size=13)
add_text(s, X0, Y_BODY + 1950000, W_FULL, 2200000, [
    ('한계 — ', 'M2 하이퍼파라미터는 실험 전 고정값 그대로이며 탐색하지 않음 (M2가 낮은 원인일 수 있음, 추정).'),
    ('한계 — ', 'M0 특징은 자체 구현 (EDA 11개 · BVP 9개). seed · 구성원 하나씩, 15명.'),
], size=12)

P.save(A.out)
print('saved', A.out, len(P.slides), 'slides')
