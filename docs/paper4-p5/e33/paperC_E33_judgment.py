# paperC_E33_judgment.py
# -----------------------------------------------------------------------------
# E33: 잔차 질량 지표 zeta0의 사전 예측 시험을 위한 고정 판정 스크립트.
# 새 run의 데이터를 보기 전에 이 파일과 thresholds_*.json, predictions_*.csv를 commit한다.
#
#   zeta0 = "현재 구적 사영(Eq. (2))으로 얻은 stage 출력에, 저장 시 직교화 + 대각 규칙(Eq. (3))을
#            적용했을 때 fresh sample에서 남는 잔차 질량"  (stage별 seed 중앙값)
#
# 등록판 v1(2026-11-23)이 초안(사용자 제공, 같은 날)에서 바꾼 것 — 사전규정 §2.2에 이유:
#   (1) 주 규칙(--rule chain): stage k의 정확 비율을 앞 stage 1..k-1이 모두 정확한 seed에서만 센다. zeta0는 앞
#       stage가 맞은 사슬(현재 구적 사영 run의 저장 모드)에서 정의되므로, 앞 stage가 무너진 뒤의 실패는 이 지표가
#       예측하는 양이 아니다(보정 집합에서 그런 stage가 문턱값을 끌어내렸다).
#   (2) 그런 seed가 N_MIN(5)보다 적은 stage는 보정에서 빼고 판정하지 않는다('n<5').
#   (3) 보조 규칙(--rule all)은 초안 그대로 모든 seed를 센다. 두 규칙의 문턱값과 예측을 모두 run 전에 commit하고,
#       논문에는 주 규칙을 쓰고 보조 규칙의 결과를 함께 밝힌다.
#   (4) zeta0가 문턱값의 1.25배 안에 있는 stage는 near_tau로 표시한다(초안 §7).
#   초안의 문턱값 규칙(SAFE, FAIL, 끊기지 않는 구간), bootstrap, drift 판정은 그대로다.
#
# 세 단계:
#   1) calibrate  : 결과를 이미 아는 run에서 문턱값 두 개를 정한다.
#        python3 paperC_E33_judgment.py calibrate calib_chain.csv thresholds_chain.json
#      calib.csv 열: run, structure, B, stage, zeta0, accurate, n
#        (accurate = 저장 시 직교화 run에서 정확한 seed 수, n = 센 seed 수)
#      규칙(보수적, 관측 범위 밖으로 외삽하지 않음):
#        tau_lo = zeta0 오름차순으로 "accurate/n >= SAFE"가 끊기지 않고 이어지는 마지막 조건의 zeta0
#        tau_hi = zeta0 내림차순으로 "accurate/n <= FAIL"이 끊기지 않고 이어지는 마지막 조건의 zeta0
#
#   2) predict    : 새 구조의 stage를 분류하고 예측을 기록한다(학습 전).
#        python3 paperC_E33_judgment.py predict thresholds_chain.json pred.csv predictions_chain.csv
#      pred.csv 열: structure, B, stage, zeta0 [, zeta0_sd, drift_pre]
#        zeta0 <= tau_lo -> safe (예측: accurate/n >= SAFE)
#        zeta0 >= tau_hi -> fail (예측: accurate/n <= FAIL)
#        그 사이          -> none (예측 없음)
#
#   3) judge      : run이 끝난 뒤 판정한다.
#        python3 paperC_E33_judgment.py judge predictions_chain.csv results.csv --rule chain [--exact exact.csv] [--drift drift.csv]
#      results.csv, exact.csv 열: geometry, B, stage, seed, accurate   (stage 1-6 전부; chain 규칙은 앞 stage를 읽는다)
#      drift.csv 열: structure, B, stage, drift_inrun                   (seed 중앙값)
#      --exact 를 주면 modes 4-6의 정확도 차(현재 구적 사영 - 저장 시 직교화)를
#      seed-cluster bootstrap(20,000회, 같은 seed 지수, 95% percentile 구간)으로 계산한다.
# -----------------------------------------------------------------------------
import json
import sys

import numpy as np
import pandas as pd

SAFE = 0.90          # safe로 치는 정확 비율 (20 seed 중 18 이상)
FAIL = 0.50          # fail로 치는 정확 비율 (20 seed 중 10 이하)
N_MIN = 5            # chain 규칙에서 stage를 세는 최소 seed 수
NEAR = 1.25          # zeta0가 문턱값의 이 배수 안이면 near_tau
DRIFT_FACTOR = 1.25  # 학습 전 drift 읽기와 run 중 값의 허용 배수 (E32-Td와 같음)
N_BOOT, BOOT_SEED = 20000, 20261123


def calibrate(calib_path, out_path):
    c = pd.read_csv(calib_path)
    dropped = c[c.n < N_MIN]
    c = c[c.n >= N_MIN].sort_values('zeta0').reset_index(drop=True)
    frac = c.accurate / c.n
    safe_run = 0
    while safe_run < len(c) and frac[safe_run] >= SAFE:
        safe_run += 1
    fail_run = 0
    while fail_run < len(c) and frac[len(c) - 1 - fail_run] <= FAIL:
        fail_run += 1
    if safe_run == 0 or fail_run == 0 or safe_run + fail_run > len(c):
        sys.exit('보정 집합에서 safe 구간과 fail 구간이 갈리지 않는다. 문턱값을 정하지 않는다.')
    tau_lo, tau_hi = float(c.zeta0[safe_run - 1]), float(c.zeta0[len(c) - fail_run])
    between = c.iloc[safe_run:len(c) - fail_run]
    out = dict(tau_lo=tau_lo, tau_hi=tau_hi, SAFE=SAFE, FAIL=FAIL, N_MIN=N_MIN, n_calibration=int(len(c)),
               n_dropped_small_n=int(len(dropped)), n_safe=int(safe_run), n_fail=int(fail_run),
               n_between=int(len(between)), calibration_file=calib_path)
    json.dump(out, open(out_path, 'w'), indent=2)
    print(c.assign(frac=frac.round(2)).to_string(index=False, float_format=lambda x: '%.3g' % x))
    if len(dropped):
        print('\nn < %d이라 뺀 조건 %d개:' % (N_MIN, len(dropped)))
        print(dropped.to_string(index=False, float_format=lambda x: '%.3g' % x))
    print('\ntau_lo = %.3g  (아래쪽 %d개 조건이 모두 정확 비율 >= %.2f)' % (tau_lo, safe_run, SAFE))
    print('tau_hi = %.3g  (위쪽 %d개 조건이 모두 정확 비율 <= %.2f)' % (tau_hi, fail_run, FAIL))
    print('사이 구간 %d개 조건: 예측하지 않는 범위' % len(between))


def predict(thr_path, pred_path, out_path):
    thr = json.load(open(thr_path))
    p = pd.read_csv(pred_path)
    p['cls'] = np.where(p.zeta0 <= thr['tau_lo'], 'safe', np.where(p.zeta0 >= thr['tau_hi'], 'fail', 'none'))
    p['prediction'] = p.cls.map({'safe': 'accurate/n >= %.2f' % thr['SAFE'], 'fail': 'accurate/n <= %.2f' % thr['FAIL'], 'none': '예측 없음'})
    near = lambda t: (p.zeta0 <= t * NEAR) & (p.zeta0 >= t / NEAR)
    p['near_tau'] = near(thr['tau_lo']) | near(thr['tau_hi'])
    p.to_csv(out_path, index=False)
    print(p.to_string(index=False, float_format=lambda x: '%.3g' % x))
    print('\nfail로 분류된 stage %d개, safe %d개, 예측 없음 %d개' % ((p.cls == 'fail').sum(), (p.cls == 'safe').sum(), (p.cls == 'none').sum()))
    if (p.cls == 'fail').sum() == 0:
        print('주의: fail로 분류된 stage가 없다. 등록 문서의 "정보량 조항"에 따라 표본 수를 줄인 run을 추가할지 정한다.')


def counts(df):
    g = df.groupby(['geometry', 'B', 'stage']).accurate.agg(['sum', 'count']).reset_index()
    return g.rename(columns={'geometry': 'structure', 'sum': 'accurate', 'count': 'n'})


def chain_counts(df):
    """stage k를 앞 stage 1..k-1이 모두 정확한 seed에서만 센다."""
    rows = []
    for (geom, B), d in df.groupby(['geometry', 'B']):
        acc = d.pivot_table(index='seed', columns='stage', values='accurate', aggfunc='first').fillna(False).astype(bool)
        for k in sorted(acc.columns):
            prev = [j for j in acc.columns if j < k]
            intact = acc[prev].all(axis=1) if prev else pd.Series(True, index=acc.index)
            rows.append(dict(structure=geom, B=B, stage=k, accurate=int(acc.loc[intact, k].sum()), n=int(intact.sum())))
    return pd.DataFrame(rows)


def bootstrap_contrast(exact, storage, modes=(4, 5, 6)):
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for (geom, B), s in storage.groupby(['geometry', 'B']):
        e = exact[(exact.geometry == geom) & (exact.B == B)]
        if e.empty:
            continue
        acc = lambda d: d[d.stage.isin(modes)].pivot_table(index='seed', values='accurate', aggfunc='mean')
        d = (acc(e).accurate.astype(float) - acc(s).accurate.astype(float)).dropna().to_numpy()
        boot = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rule = 1 if lo > 0 else (3 if hi < 0 else 2)
        rows.append(dict(structure=geom, B=B, seeds=len(d), diff=d.mean(), lo=lo, hi=hi, rule=rule))
    return pd.DataFrame(rows)


def judge(pred_path, res_path, rule='chain', exact_path=None, drift_path=None):
    if rule not in ('chain', 'all'):
        sys.exit('--rule은 chain 또는 all')
    p = pd.read_csv(pred_path)
    res = pd.read_csv(res_path)
    res['accurate'] = res.accurate.astype(bool)
    m = p.merge(chain_counts(res) if rule == 'chain' else counts(res), on=['structure', 'B', 'stage'], how='left')
    m['frac'] = m.accurate / m.n
    hit = ((m.cls == 'safe') & (m.frac >= SAFE)) | ((m.cls == 'fail') & (m.frac <= FAIL))
    m['verdict'] = np.where(m.cls == 'none', '-', np.where(m.n < N_MIN, 'n<%d' % N_MIN, np.where(hit, 'Hit', 'Miss')))
    cols = ['structure', 'B', 'stage', 'zeta0', 'cls', 'near_tau', 'accurate', 'n', 'verdict']
    print('규칙: %s' % rule)
    print(m[[c for c in cols if c in m.columns]].to_string(index=False, float_format=lambda x: '%.3g' % x))
    tested = m[(m.cls != 'none') & (m.n >= N_MIN)]
    print('\nE33-Z(%s): 예측한 stage %d개 중 Hit %d개 (fail %d/%d, safe %d/%d); n<%d로 판정하지 않은 예측 %d개' % (
        rule, len(tested), (tested.verdict == 'Hit').sum(),
        ((tested.cls == 'fail') & (tested.verdict == 'Hit')).sum(), (tested.cls == 'fail').sum(),
        ((tested.cls == 'safe') & (tested.verdict == 'Hit')).sum(), (tested.cls == 'safe').sum(),
        N_MIN, ((m.cls != 'none') & (m.n < N_MIN)).sum()))
    if exact_path:
        ex = pd.read_csv(exact_path)
        ex['accurate'] = ex.accurate.astype(bool)
        b = bootstrap_contrast(ex, res)
        any_fail = p[p.stage.isin([4, 5, 6])].groupby(['structure', 'B']).cls.apply(lambda s: (s == 'fail').any()).rename('fail_predicted').reset_index()
        b = b.merge(any_fail, on=['structure', 'B'], how='left')
        b['predicted_rule'] = np.where(b.fail_predicted, 1, 2)
        b['verdict'] = np.where(b.rule == b.predicted_rule, 'Hit', 'Miss')
        print('\nE33-P: modes 4-6 정확도 차 (현재 구적 사영 - 저장 시 직교화), 95% seed-cluster bootstrap')
        print(b.to_string(index=False, float_format=lambda x: '%+.3f' % x))
    if drift_path and 'drift_pre' in p.columns:
        d = p.merge(pd.read_csv(drift_path), on=['structure', 'B', 'stage'])
        d = d[d.stage.isin([4, 5, 6])]
        d['ratio'] = d.drift_inrun / d.drift_pre
        d['verdict'] = np.where(d.ratio.isna(), '-', np.where((d.ratio <= DRIFT_FACTOR) & (d.ratio >= 1 / DRIFT_FACTOR), 'Hit', 'Miss'))
        print('\nE33-D: run 중 drift / 학습 전 읽기 (허용 배수 %.2f)' % DRIFT_FACTOR)
        print(d[['structure', 'B', 'stage', 'drift_pre', 'drift_inrun', 'ratio', 'verdict']].to_string(index=False, float_format=lambda x: '%.3g' % x))


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == 'calibrate':
        calibrate(a[1], a[2])
    elif len(a) == 4 and a[0] == 'predict':
        predict(a[1], a[2], a[3])
    elif len(a) >= 3 and a[0] == 'judge':
        opt = dict(zip(a[3::2], a[4::2]))
        judge(a[1], a[2], opt.get('--rule', 'chain'), opt.get('--exact'), opt.get('--drift'))
    else:
        sys.exit('usage: calibrate | predict | judge  (파일 머리의 설명 참조)')
