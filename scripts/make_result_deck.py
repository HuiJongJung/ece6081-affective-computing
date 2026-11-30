# -*- coding: utf-8 -*-
"""실험 결과 덱: 실험 계획 덱(docs/experiment_plan.pptx)의 서식을 그대로 쓰고 슬라이드만 새로 만든다.

results/tables/*.csv 와 results/scores/*.csv 만 읽는다 (덱의 표 · 그림 · 상관값은 모두 여기서 계산).
분석 문장 안의 수치는 2026-11-26 WESAD 실행(커밋 07bd9e1) 결과를 옮겨 적은 것이므로, 결과가 바뀌면 문장도 고쳐야 한다.

사용: python scripts/make_result_deck.py [--plan docs/experiment_plan.pptx] [--results results] [--out docs/experiment_results.pptx]
필요: python-pptx
"""
import copy, sys
import pandas as pd
from scipy.stats import spearmanr
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.oxml.ns import qn
from lxml import etree

import argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--plan', default=str(ROOT / 'docs' / 'experiment_plan.pptx'))
ap.add_argument('--results', default=str(ROOT / 'results'))
ap.add_argument('--out', default=str(ROOT / 'docs' / 'experiment_results.pptx'))
A = ap.parse_args()
SRC, RES, OUT = A.plan, A.results, A.out
BLACK = RGBColor(0, 0, 0)
X0, W_FULL = 548640, 11091672          # 계획 덱의 왼쪽 여백 · 본문 폭
Y_BODY = 1280160

P = Presentation(SRC)
slides = list(P.slides)
title_slide = slides[0]
slnum_el = copy.deepcopy([s for s in slides[1].shapes if s.name.startswith('Slide Number')][0]._element)
rule_el = copy.deepcopy([s for s in slides[10].shapes if s.name == 'rule_198'][0]._element)

# 표지만 남기고 나머지 슬라이드 제거
sldIdLst = P.slides._sldIdLst
for sldId in list(sldIdLst)[1:]:
    P.part.drop_rel(sldId.get(qn('r:id')))
    sldIdLst.remove(sldId)

# 꼬리말: 실험 계획 → 실험 결과
L_CONTENT = [l for l in P.slide_layouts if l.name == 'CONTENT'][0]
for sh in L_CONTENT.shapes:
    if sh.has_text_frame and '프로젝트 실험 계획' in sh.text_frame.text:
        r = sh.text_frame.paragraphs[0].runs[0]
        r.text = r.text.replace('프로젝트 실험 계획', '프로젝트 실험 결과')
        for extra in sh.text_frame.paragraphs[0].runs[1:]:
            extra._r.getparent().remove(extra._r)

# 표지 글자만 교체 (서식 유지)
def replace_text(shape, lines):
    ps = shape.text_frame.paragraphs
    for p, new in zip(ps, lines):
        p.runs[0].text = new
        for extra in p.runs[1:]:
            p._p.remove(extra._r)
for sh in title_slide.shapes:
    if sh.name == 'Text 0':
        replace_text(sh, ['ECE6081 감성컴퓨팅 프로젝트', '실험 결과 및 연구 질문 답변'])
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


def add_rule(slide, y):
    el = copy.deepcopy(rule_el)
    el.find(qn('p:spPr')).find(qn('a:xfrm')).find(qn('a:off')).set('y', str(int(y)))
    slide.shapes._spTree.append(el)


def _border(tcPr, tag):
    ln = etree.SubElement(tcPr, qn(tag), w='9525', cap='flat', cmpd='sng', algn='ctr')
    sf = etree.SubElement(ln, qn('a:solidFill'))
    etree.SubElement(sf, qn('a:srgbClr'), val='8C8C8C')
    etree.SubElement(ln, qn('a:prstDash'), val='solid')


def add_table(slide, rows, x, y, col_w, row_h=221000, size=10, bold_first_col=True, bold_rows=(), align=None):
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
            lines = str(rows[i][j]).split('\n')
            for k, line in enumerate(lines):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = (align[j] if align else PP_ALIGN.CENTER)
                r = p.add_run()
                r.text = line
                r.font.size = Pt(size)
                r.font.color.rgb = BLACK
                r.font.bold = (i == 0) or (j == 0 and bold_first_col) or (i in bold_rows)
            tcPr = c._tc.get_or_add_tcPr()
            for ch in list(tcPr):
                tcPr.remove(ch)
            for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
                _border(tcPr, tag)
            sf = etree.SubElement(tcPr, qn('a:solidFill'))
            etree.SubElement(sf, qn('a:srgbClr'), val='E6E6E6' if i == 0 else 'FFFFFF')
    return tbl


def add_text(slide, x, y, w, h, paras, size=12.5, bullet=True, space_after=5):
    """paras: [(굵은 머리, 본문)] 또는 문자열. 계획 덱의 bullets_199와 같은 모양 (– 글머리)."""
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
        if bullet:
            pPr.set('marL', '228600'); pPr.set('indent', '-228600')
            etree.SubElement(pPr, qn('a:buSzPct'), val='100000')
            etree.SubElement(pPr, qn('a:buChar'), char='–')
        else:
            pPr.set('marL', '0'); pPr.set('indent', '0')
            etree.SubElement(pPr, qn('a:buNone'))
        p.space_after = Pt(space_after)
        for txt, b in ((head, True), (body, False)):
            if not txt:
                continue
            r = p.add_run()
            r.text = txt
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), b, BLACK
    return tb


def answer_box(slide, x, y, w, label, text, h=None, size=13.5):
    """계획 덱 9장의 'RQ1' 상자(회색 바탕 · 검정 테두리)와 같은 모양의 '답' 상자 + 오른쪽 답 문장."""
    lw = 786384
    h = h or 384048
    b = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(lw), Emu(h))
    b.fill.solid(); b.fill.fore_color.rgb = RGBColor(0xE6, 0xE6, 0xE6)
    b.line.color.rgb = BLACK; b.line.width = Pt(1)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size, r.font.bold, r.font.color.rgb = Pt(13), True, BLACK
    t = slide.shapes.add_textbox(Emu(x + lw + 91440), Emu(y), Emu(w - lw - 91440), Emu(h))
    tf = t.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = tf._txBody.find(qn('a:bodyPr'))
    for k in ('lIns', 'tIns', 'rIns', 'bIns'):
        bp.set(k, '0')
    r = tf.paragraphs[0].add_run(); r.text = text
    r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, BLACK


def style_chart(ch, xt, yt, xr=None, yr=None):
    ch.has_legend = False
    ch.font.size = Pt(10)
    ch.font.color.rgb = BLACK
    for ax, t, rg in ((ch.category_axis, xt, xr), (ch.value_axis, yt, yr)):
        ax.has_title = True
        ax.axis_title.text_frame.text = t
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
        ax.has_major_gridlines = False
        ax.format.line.color.rgb = RGBColor(0x8C, 0x8C, 0x8C)
        ax.tick_labels.font.size = Pt(9)
        ax.tick_label_position = XL_TICK_LABEL_POSITION.LOW
        if rg:
            ax.minimum_scale, ax.maximum_scale = rg


def scatter(slide, x, y, w, h, xs, ys, labels, xt, yt, xr=None, yr=None):
    cd = XyChartData()
    s = cd.add_series('참가자')
    for a, b in zip(xs, ys):
        s.add_data_point(a, b)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Emu(x), Emu(y), Emu(w), Emu(h), cd)
    ch = gf.chart
    style_chart(ch, xt, yt, xr, yr)
    ser = ch.plots[0].series[0]
    ser.format.line.fill.background()
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 6
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = BLACK
    ser.marker.format.line.color.rgb = BLACK
    for i, lab in enumerate(labels):
        dl = ser.points[i].data_label
        dl.has_text_frame = True
        dl.text_frame.text = lab
        dl.text_frame.paragraphs[0].runs[0].font.size = Pt(8)
        dl.position = XL_LABEL_POSITION.RIGHT
    return ch


def f3(v):
    return f'{v:.3f}'


# ---------- 값 읽기 ----------
T1 = pd.read_csv(f'{RES}/tables/table1_common.csv')
T2 = pd.read_csv(f'{RES}/tables/table2_rq1.csv')
T3 = pd.read_csv(f'{RES}/tables/table3_rq2.csv')
T4 = pd.read_csv(f'{RES}/tables/table4_rq3.csv')
T5 = pd.read_csv(f'{RES}/tables/table5_rq4.csv')
RQ3W = pd.read_csv(f'{RES}/scores/rq3_weight_scores.csv')
COND_KO = {'eda': 'EDA', 'bvp': 'BVP', 'feature_fusion': '특징 융합', 'prediction_fusion': '예측 융합'}
d1 = T2.iloc[:15].set_index('subject').astype(float)
SUBJ = list(d1.index)

# ---------- 2장: 결과 요약 ----------
s = new_slide('결과 요약 — 연구 질문별 답')
rows = [['RQ', '질문', '답', '근거 (M2, 15명 평균 Macro-F1)'],
        ['RQ1', '융합은 모든 참가자에게\n이득인가', '아니다. BVP 단독보다\n나빠진 참가자가 더 많다',
         '예측 융합: BVP 대비 개선 6 · 악화 8명 (특징 융합 5 · 10명)\n두 단일 신호보다 모두 나은 참가자는 4명'],
        ['RQ2', 'BVP 품질이 낮아지면\n어떻게 되는가', '융합은 BVP보다 덜 떨어지지만\n강한 잡음에서는 EDA보다 나빠진다',
         '깨끗 → 0 dB 하락: BVP −0.517, 특징 융합 −0.409, 예측 융합 −0.355\n0 dB 예측 융합 0.370 < EDA 단독 0.516'],
        ['RQ3', '0.5 : 0.5 가중치는\n타당한가', '아니다. 15개 fold 모두 w* ≤ 0.5\n(14개 fold는 BVP 쪽)',
         'w* 평균 0.233, F1 0.725 → 0.804 (개선 10 · 악화 3 · 동률 2명)\n그래도 BVP 단독 0.825보다는 낮다'],
        ['RQ4', '융합 이득은\n앙상블 효과인가', '교차 모달 이득이 없다.\n같은 BVP 두 개가 더 낫다',
         'BVP + BVP 0.832 > EDA + BVP 0.725 (EDA + BVP가 나쁜 참가자 10명)\n같은 신호 앙상블 이득은 +0.007 ~ +0.008로 작다']]
add_table(s, rows, X0, Y_BODY, [822960, 2148840, 3017520, 5102352], row_h=640080, size=11,
          align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT])
add_rule(s, 4700000)
add_text(s, X0, 4800000, W_FULL, 1400000, [
    ('한 줄 결론 — ', '이번 설정의 M2는 EDA 성능이 낮아(0.516) 어떤 융합도 BVP 단독(0.825)을 넘지 못했다. 융합 이득은 EDA가 BVP만큼 잘 되는 참가자에게서만 나타난다 (RQ1 분석: 두 신호의 F1 차와 융합 이득의 순위상관 0.80).'),
    ('읽는 법 — ', '모든 값은 LOSO 15-fold에서 참가자별 Macro-F1을 구한 뒤 15명 평균 ± 표준편차. 개선 / 악화는 참가자 수.')])

# ---------- 3장: 실험 설정 ----------
s = new_slide('실행한 실험과 설정')
rows = [['항목', '내용'],
        ['데이터', 'WESAD 손목 EDA 4 Hz · BVP 64 Hz, 15명 (S2–S17, S1 · S12 제외). 60초 구간 513개 = Baseline 282 · Amusement 79 · Stress 152'],
        ['평가', 'LOSO 15-fold (평가 1명 · 학습 14명), 참가자별 Macro-F1 → 15명 평균 ± SD. 분류 임곗값 0.5, seed 42'],
        ['모델', 'M0 수작업 특징 + LR / M1 1D-ResNet + Linear (지도학습) / M2 교차 모달 JEPA 사전학습 → 인코더 동결 + Linear (제안 모델)'],
        ['RQ1', 'M2 공통 실험 결과 재사용. 오류 중복 = Jaccard (둘 다 틀린 구간 / 하나라도 틀린 구간)'],
        ['RQ2', 'M2에 BVP 원신호 백색 가우시안 잡음, SNR 10 dB(약) · 0 dB(강), 평가 때만 (재학습 없음)'],
        ['RQ3', 'w = EDA 가중치 (p = w · p_EDA + (1 − w) · p_BVP), 후보 0 ~ 1 · 0.1 간격. 학습 14명 안 3-fold로 w* 선택 (fold마다 JEPA 다시 사전학습)'],
        ['RQ4', 'M2를 seed 43으로 한 번 더 학습 → EDA + EDA · BVP + BVP · EDA + BVP (확률 평균)'],
        ['설정값', 'configs/experiments.yaml의 미정(TODO) 값은 코드 기본값 그대로 사용, 결과를 보고 바꾸지 않음'],
        ['실행', 'RTX 5090 1장, 본 실험 9단계 합계 39분 30초 (RQ3 16분 32초 · M2 8분 51초 · M2 seed 43 10분 3초)']]
add_table(s, rows, X0, Y_BODY, [1188720, 9902952], row_h=420000, size=11,
          align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT])

# ---------- 4장: 공통 실험 ----------
s = new_slide('결과표 ① 공통 실험 — 모델 3종 × 조건 4종')
rows = [['모델', '조건', 'Macro-F1\n(평균 ± SD)', 'Baseline 오탐\nn / N (%)', 'Amusement 오탐\nn / N (%)', 'Stress 누락\nn / N (%)']]
for _, r in T1.iterrows():
    rows.append([r['model'], COND_KO[r['condition']]] + [r.iloc[k] for k in range(2, 6)])
for i in range(1, len(rows)):                     # 모델 이름은 그룹 첫 줄에만
    if (i - 1) % 4:
        rows[i][0] = ''
tbl = add_table(s, rows, X0, Y_BODY, [594360, 868680, 1143000, 1143000, 1188720, 1143000], row_h=290000, size=10)
for k in range(3):
    tbl.cell(1 + 4 * k, 0).merge(tbl.cell(4 + 4 * k, 0))
tbl.rows[0].height = Emu(420000)
RX = X0 + 6080760 + 228600
RW = X0 + W_FULL - RX
add_text(s, RX, Y_BODY, RW, 4900000, [
    ('단일 신호 — ', '세 모델 모두 BVP > EDA. 차이는 M2에서 가장 크다 (0.825 vs 0.516).'),
    ('심층 표현 기여 (M1 − M0) — ', '네 조건 모두 음수: EDA −0.134, BVP −0.045, 특징 융합 −0.044, 예측 융합 −0.063.'),
    ('사전학습 기여 (M2 − M1) — ', '네 조건 모두 음수: EDA −0.092, BVP −0.008, 특징 융합 −0.140, 예측 융합 −0.085. 이번 설정에서는 JEPA 사전학습의 이득이 없다.'),
    ('융합 vs 단일 — ', '어느 모델에서도 융합 평균이 BVP 단독을 넘지 못한다 (M0 0.870 · 0.873 vs 0.878).'),
    ('오류 위치 — ', 'M2 EDA는 Stress 누락 47.4%, Baseline 오탐 38.3%로 모든 조건에서 많이 틀린다. M2 특징 융합은 EDA 오류를 물려받아 오탐이 BVP 단독보다 늘어난다 (Baseline 15.2% → 28.0%).'),
], size=12)

# ---------- 5장: RQ1 표 ----------
s = new_slide('RQ1 — 융합은 모든 참가자에게 이득인가')
rows = [['참가자', 'F1 EDA', 'F1 BVP', 'F1 특징 융합', 'F1 예측 융합', '오류 중복']]
for sj in SUBJ:
    rows.append([sj] + [f3(d1.loc[sj, c]) for c in ['eda', 'bvp', 'feature_fusion', 'prediction_fusion', 'error_overlap']])
m = T2.set_index('subject').loc['mean ± SD']
rows.append(['평균 ± SD'] + [m[c] for c in ['eda', 'bvp', 'feature_fusion', 'prediction_fusion']] + [m['error_overlap'].replace(' ± ', '±')])
rows.append(['개선 / 악화 (명)', '—', '—', '11/4 · 5/10', '12/3 · 6/8', '—'])
add_table(s, rows, X0, Y_BODY, [1216152, 1051560, 1051560, 1051560, 1051560, 914400], row_h=221000, size=10)
RX = X0 + 6336792 + 228600
RW = X0 + W_FULL - RX
answer_box(s, RX, Y_BODY, RW, '답', '아니다. 융합으로 BVP 단독보다 나빠지는 참가자가 더 많다.', h=640080)
add_text(s, RX, Y_BODY + 760000, RW, 3200000, [
    ('EDA 대비 — ', '대부분 좋아진다 (예측 융합 12/15명, 특징 융합 11/15명).'),
    ('BVP 대비 — ', '나빠진 사람이 더 많다 (예측 융합 개선 6 · 악화 8명, 특징 융합 5 · 10명). 두 단일 신호보다 모두 나은 참가자는 4명.'),
    ('나빠진 참가자의 특징 — ', '예측 융합이 BVP보다 나빠진 8명(S5 · S6 · S7 · S8 · S11 · S13 · S15 · S17)은 모두 EDA F1이 0.46 미만이다. 약한 EDA 확률이 절반 섞이면서 BVP 판단을 깎는다.'),
    ('개선 / 악화 행 — ', '"EDA 대비 · BVP 대비" 순서.'),
], size=12)

# ---------- 6장: RQ1 분석 (산점도) ----------
s = new_slide('RQ1 분석 — 융합 이득을 가르는 것은 오류 중복이 아니라 성능 차')
gain = d1.prediction_fusion - d1.bvp
gap = d1.eda - d1.bvp
rho1 = spearmanr(d1.error_overlap, gain)
rho2 = spearmanr(gap, gain)
rho1f = spearmanr(d1.error_overlap, d1.feature_fusion - d1.bvp)
rho2f = spearmanr(gap, d1.feature_fusion - d1.bvp)
print('RQ1 rho', rho1, rho2, rho1f, rho2f)
CW, CH = 5440000, 3300000
scatter(s, X0, Y_BODY, CW, CH, list(d1.error_overlap), list(gain), SUBJ,
        'EDA · BVP 오류 중복 (Jaccard)', '융합 이득 (예측 융합 − BVP)', (0, 0.35), (-0.6, 0.3))
scatter(s, X0 + CW + 211672, Y_BODY, CW, CH, list(gap), list(gain), SUBJ,
        'EDA F1 − BVP F1', '융합 이득 (예측 융합 − BVP)', (-1.0, 0.5), (-0.6, 0.3))
add_text(s, X0, Y_BODY + CH + 30000, CW, 400000,
         [f'(가) 오류 중복 vs 이득: 순위상관 ρ = {rho1.statistic:.2f} (p = {rho1.pvalue:.2f})'], size=11, bullet=False)
add_text(s, X0 + CW + 211672, Y_BODY + CH + 30000, CW, 400000,
         [f'(나) 두 신호의 성능 차 vs 이득: ρ = {rho2.statistic:.2f} (p < 0.001)'], size=11, bullet=False)
add_rule(s, 5150000)
add_text(s, X0, 5230000, W_FULL, 1150000, [
    ('오류 중복 — ', f'"오류가 덜 겹칠수록 융합 이득이 크다"는 관계는 보이지 않는다 (예측 융합 ρ = {rho1.statistic:.2f}, 특징 융합 ρ = {rho1f.statistic:.2f}, 둘 다 p > 0.6). 15명 중 7명은 두 신호가 같이 틀린 구간이 없어 중복이 0이다.'),
    ('성능 차 — ', f'EDA가 BVP만큼 되는 참가자일수록 이득이 크다 (예측 융합 ρ = {rho2.statistic:.2f}, 특징 융합 ρ = {rho2f.statistic:.2f}, p = {rho2f.pvalue:.3f}). 이득이 난 S10 · S9는 EDA가 BVP보다 좋은 참가자다.'),
], size=12)

# ---------- 7장: RQ2 ----------
s = new_slide('RQ2 — BVP 품질이 낮아지면 어떻게 되는가')
rows = [['조건', '깨끗', '약 (SNR = 10 dB)', '강 (SNR = 0 dB)']]
for _, r in T3.iterrows():
    rows.append([COND_KO[r['condition']], r.iloc[1], r.iloc[2], r.iloc[3]])
add_table(s, rows, X0, Y_BODY, [1554480, 1463040, 1600200, 1600200], row_h=320000, size=10)
mean_of = lambda v: float(v.split(' ± ')[0])
rows2 = [['조건', '하락 (깨끗 → 약)', '하락 (깨끗 → 강)', 'EDA 단독보다 낮은\n참가자 (약 · 강)']]
R2 = pd.read_csv(f'{RES}/scores/rq2_per_subject.csv').pivot_table(index=['noise_level', 'subject'], columns='condition', values='macro_f1')
below = {'eda': '—'}
for c in ['bvp', 'feature_fusion', 'prediction_fusion']:
    below[c] = ' · '.join(str(int((R2.loc[lv][c] < R2.loc[lv]['eda']).sum())) for lv in ('weak', 'strong'))
print('RQ2 EDA보다 낮은 참가자', below)
for _, r in T3.iterrows():
    c0, c1, c2 = (mean_of(r.iloc[k]) for k in (1, 2, 3))
    rows2.append([COND_KO[r['condition']], f'{c1 - c0:+.3f} ({(c1 - c0) / c0:+.0%})'.replace('-', '−'), f'{c2 - c0:+.3f} ({(c2 - c0) / c0:+.0%})'.replace('-', '−'), below[r['condition']]])
rows2[1][1] = rows2[1][2] = '0 (잡음 없음)'
add_table(s, rows2, X0, Y_BODY + 1850000, [1554480, 1463040, 1600200, 1600200], row_h=320000, size=10)
s.shapes[-1].table.rows[0].height = Emu(420000)
RX = X0 + 6217920 + 228600
RW = X0 + W_FULL - RX
answer_box(s, RX, Y_BODY, RW, '답', '융합은 BVP 단독보다 덜 떨어지지만, 강한 잡음에서는 EDA 단독보다 나빠진다.', h=640080)
add_text(s, RX, Y_BODY + 760000, RW, 3600000, [
    ('덜 떨어지는가 — ', '그렇다. 0 dB에서 BVP −0.517, 특징 융합 −0.409, 예측 융합 −0.355. 다만 깨끗할 때부터 융합이 BVP보다 낮아서 남는 값은 비슷하게 낮다.'),
    ('잡음에 강한 쪽 — ', '예측 융합. 모든 수준에서 특징 융합보다 높다 (0.483 vs 0.372, 0.370 vs 0.277).'),
    ('EDA보다 나빠지는가 — ', '그렇다. 약한 잡음에서 이미 평균이 EDA 단독(0.516)보다 낮고, 0 dB 예측 융합은 0.370으로 15명 중 10명이 EDA 단독보다 낮다.'),
    ('해석 — ', '가중치를 0.5로 고정하고 재학습하지 않아 망가진 BVP 확률이 그대로 절반 반영된다. 10 dB에서도 BVP가 0.825 → 0.405로 반 토막 나, M2 BVP 표현이 잡음에 매우 약하다.'),
], size=12)

# ---------- 8장: RQ3 ----------
s = new_slide('RQ3 — 0.5 : 0.5 가중치는 타당한가')
d4 = T4.iloc[:15].set_index('subject')
rows = [['평가 참가자 (fold)', '선택된 w*', 'F1 (0.5 : 0.5)', 'F1 (w*)']]
for sj in SUBJ:
    rows.append([sj, f'{float(d4.loc[sj, "w_star"]):g}', f3(float(d4.loc[sj, 'f1_equal'])), f3(float(d4.loc[sj, 'f1_wstar']))])
m = T4.set_index('subject').loc['mean ± SD']
rows.append(['평균 ± SD', m['w_star'], m['f1_equal'], m['f1_wstar']])
rows.append(['개선 / 악화 / 동률', '—', '—', '10 / 3 / 2'])
add_table(s, rows, X0, Y_BODY, [1554480, 1188720, 1371600, 1371600], row_h=221000, size=10)
RX = X0 + 5486400 + 228600
RW = X0 + W_FULL - RX
answer_box(s, RX, Y_BODY, RW, '답', '아니다. 학습 참가자로 고른 w*는 모두 0.5 이하(14개 fold는 BVP 쪽)이고, 바꾸면 평균 F1이 0.725 → 0.804로 오른다.', h=640080, size=12.5)
curve = RQ3W.groupby('w').inner_macro_f1.mean()
cd = XyChartData()
se = cd.add_series('내부 검증')
for wv, fv in curve.items():
    se.add_data_point(float(wv), float(fv))
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Emu(RX), Emu(Y_BODY + 720000), Emu(RW), Emu(1900000), cd)
ch = gf.chart
style_chart(ch, 'w (EDA 가중치) — 15 fold 평균', '내부 검증 F1', (0, 1), (0.5, 0.8))
ser = ch.plots[0].series[0]
ser.format.line.color.rgb = BLACK; ser.format.line.width = Pt(1.5)
ser.smooth = False
ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = 5
ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = BLACK
ser.marker.format.line.color.rgb = BLACK
add_text(s, RX, Y_BODY + 2680000, RW, 2400000, [
    ('방향 — ', 'w* = 0 (2개) · 0.1 (3) · 0.2 (3) · 0.3 (3) · 0.4 (3) · 0.5 (1), 평균 0.233 ± 0.154. 0.5를 넘는 fold는 없다.'),
    ('안정성 — ', f'방향은 일정하지만 값은 0 ~ 0.4로 흩어진다. 내부 검증 F1이 w 0 ~ 0.4에서 거의 평평해({curve.loc[0:0.4].min():.3f} ~ {curve.loc[0:0.4].max():.3f}) 작은 차이로 w*가 갈린다 (위 그림).'),
    ('이득의 분포 — ', '이득 합의 61%가 3명(S11 +0.367, S7 +0.331, S6 +0.285)에게서 나온다. EDA가 잘 되는 S10은 −0.259로 크게 나빠진다.'),
    ('한계 — ', 'w*를 써도 BVP 단독(0.825)보다 낮다.'),
], size=11.5, space_after=4)

# ---------- 9장: RQ4 ----------
s = new_slide('RQ4 — 융합 이득은 앙상블 효과인가')
rows = [['구성', 'Macro-F1 (평균 ± SD)', '구성원 간 불일치율', 'EDA + BVP가\n나음 / 나쁨 (명)']]
for _, r in T5.iterrows():
    name = 'EDA + BVP (예측 융합)' if r.iloc[0].startswith('EDA + BVP') else r.iloc[0]
    rows.append([name, r.iloc[1], r.iloc[2], r.iloc[3]])
add_table(s, rows, X0, Y_BODY, [1828800, 1600200, 1463040, 1463040], row_h=330000, size=10, bold_rows=(7,))
s.shapes[-1].table.rows[0].height = Emu(420000)
add_text(s, X0, Y_BODY + 2800000, 6355080, 900000, [
    '마지막 열: EDA + BVP가 그 구성보다 나은 참가자 / 나쁜 참가자. 예: BVP + BVP 줄의 "3 / 10" = EDA + BVP가 나은 참가자 3명, 나쁜 참가자 10명.',
    '불일치율: 두 구성원의 예측(임곗값 0.5)이 다른 구간의 비율.'], size=10.5)
RX = X0 + 6355080 + 228600
RW = X0 + W_FULL - RX
answer_box(s, RX, Y_BODY, RW, '답', '교차 모달 융합의 이득은 확인되지 않았다. 같은 BVP 모델 두 개의 앙상블이 EDA + BVP보다 낫다.', h=640080, size=12.5)
add_text(s, RX, Y_BODY + 760000, RW, 3600000, [
    ('같은 신호 앙상블 — ', '모델 두 개 효과는 작다: EDA +0.008 (0.516 → 0.524), BVP +0.007 (0.825 → 0.832).'),
    ('교차 모달 — ', 'EDA + BVP 0.725 < BVP + BVP 0.832. EDA + BVP가 BVP + BVP보다 나은 참가자 3명, 나쁜 참가자 10명.'),
    ('다양성 — ', '불일치율은 EDA + BVP 0.444로 같은 신호 앙상블(0.043 · 0.053)의 8 ~ 10배다. 다양성은 크지만 한쪽(EDA)이 약해 이득으로 이어지지 않는다.'),
    ('정리 — ', 'EDA + BVP가 EDA 앙상블보다 높은 것(12 / 3명)은 BVP가 더해진 효과로 보인다. 융합 이득을 주장하려면 EDA 성능부터 올라와야 한다.'),
], size=12)

# ---------- 10장: 종합 · 한계 ----------
s = new_slide('종합과 한계')
add_text(s, X0, Y_BODY, W_FULL, 2300000, [
    ('종합 — ', '네 질문의 답이 모두 같은 원인을 가리킨다: M2의 EDA 성능이 낮아(0.516) 융합이 BVP 단독을 넘지 못한다. 융합이 이득인 참가자는 EDA가 BVP만큼 되는 소수다 (RQ1).'),
    ('가중치 — ', '0.5 : 0.5는 약한 EDA에 너무 큰 몫을 준다. 학습 참가자로 고른 가중치(평균 0.23)가 이를 일관되게 보여 주고 F1도 오르지만, 최적 가중으로도 BVP 단독을 넘지 못한다 (RQ3).'),
    ('잡음 — ', '예측 융합이 잡음에 가장 덜 민감하지만, 고정 가중치로는 강한 잡음에서 EDA 단독보다 나빠진다 (RQ2).'),
    ('M0 참고 — ', '수작업 특징(M0)에서도 융합 평균(0.870 · 0.873)이 BVP 단독(0.878)과 비슷하다. 다만 M0는 예측 융합이 두 단일 신호보다 모두 나은 참가자가 6명으로 M2(4명)보다 많다.'),
], size=13)
add_rule(s, Y_BODY + 2450000)
add_text(s, X0, Y_BODY + 2550000, W_FULL, 2300000, [
    ('한계 — ', 'ResNet · JEPA 하이퍼파라미터(사전학습 60 epoch 등)는 configs/experiments.yaml의 미정(TODO) 값을 기본값 그대로 썼다. M2가 M0 · M1보다 낮은 원인일 수 있다 (추정).'),
    ('한계 — ', 'M0 특징은 제공 기준 코드 대신 자체 구현 (EDA 11개 · BVP 9개). 특징 계산 실패는 0 / 513 구간.'),
    ('한계 — ', 'seed 하나(RQ4만 둘), 15명. 참가자 하나가 평균을 크게 움직인다. 상관은 15점 Spearman.'),
    ('한계 — ', 'RQ1 오류 중복 정의 · RQ2 잡음 종류 · RQ3 동률 처리 · RQ4 다양성 방식은 decisions.md에서 미정인 채 코드 기본값으로 돌렸다.'),
], size=12)

P.save(OUT)
print('saved', OUT, len(P.slides), 'slides')
