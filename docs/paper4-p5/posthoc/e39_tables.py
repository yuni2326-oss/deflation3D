"""E39 표의 수 — 등록 함수(`p5_stats.e39_cells`·`_e39_hist`)로 기록과 이력을 읽는다.

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e39_tables.py > docs/paper4-p5/posthoc/e39_tables.txt
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

DATA = "docs/_generated/data/paper4"
NAME = {"lb05": "L-bracket", "lb04": "held-out L-bracket"}
ITS = (20000, 26666, 33333, 40000)
pct = lambda v: f"{100 * v:.2f}%"  # noqa: E731
mac4 = lambda c: f"{c['mac']:.4f}"  # noqa: E731


def has(tag):
    return os.path.exists(os.path.join(DATA, f"p5_neural_{tag}_records.jsonl"))


def hours(tag):
    """학습 GPU-시간: 실행 csv의 `seconds` 합(E38 결과 문서 §2.1과 같은 출처)."""
    p = os.path.join(DATA, f"p5_neural_{tag}.csv")
    if not os.path.exists(p):
        return float("nan")
    with open(p) as f:
        return sum(float(r["seconds"]) for r in csv.DictReader(f)) / 3600


for s in ("lb05", "lb04"):
    lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
    tg = list(run.E39_TARGET_SEEDS)
    t_ext, t_rei, t_prop = (run.e39_tag(s, a) for a in run.E39_ARMS)
    b1 = st.e39_cells(st.load(DATA, run.e38_tag(s, "minus", 1)), 1, lam)
    b3 = st.e39_cells(st.load(DATA, run.e38_tag(s, "minus", 2)), 3, lam)
    ext = st.e39_cells(st.load(DATA, t_ext), 1, lam)
    rei = st.e39_cells(st.load(DATA, t_rei), 1, lam)
    He, every = st._e39_hist(DATA, t_ext)
    Hb1, _ = st._e39_hist(DATA, run.e38_tag(s, "minus", 1))
    Hr, _ = st._e39_hist(DATA, t_rei)
    L0b = {k: float(Hb1[0][k]) / lam[1] for k in b1}
    L0r = {k: float(Hr[0][k]) / lam[1] for k in rei}
    rk = lambda L: {k: i + 1 for i, k in enumerate(sorted(L, key=lambda k: (-L[k], k)))}  # noqa: E731
    rb, rr = rk(L0b), rk(L0r)
    ctrl = [k for k in b1 if k not in tg]
    print(f"===== {s} ({NAME[s]}), λ1 = {lam[1]:.6g}, λ3 = {lam[3]:.6g}")
    print("-- 표 6 (자리 1)")
    for lab, c, h in (("SF-2B", b1, hours(run.e38_tag(s, "minus", 1))),
                      ("ext", ext, hours(t_ext)), ("reinit", rei, hours(t_rei))):
        print(f"{lab:7s} 정확 {sum(v['ok'] for v in c.values())}/20, 표적 정확 {sum(c[k]['ok'] for k in tg)}/2, "
              f"표적 e {', '.join(pct(c[k]['e']) for k in tg)}, 표적 MAC {', '.join(mac4(c[k]) for k in tg)}, "
              f"전체 e 중앙값 {pct(np.median([v['e'] for v in c.values()]))}, 대조 e 중앙값 "
              f"{pct(np.median([c[k]['e'] for k in ctrl]))} 최대 {pct(max(c[k]['e'] for k in ctrl))}, "
              f"틀린 칸 {[k for k in c if not c[k]['ok']]}, 시간 {h:.2f} h")
    print(f"새 실패(ext, 대조): {[k for k in ctrl if b1[k]['ok'] and not ext[k]['ok']]}; "
          f"(reinit, 대조): {[k for k in ctrl if b1[k]['ok'] and not rei[k]['ok']]}")
    print("-- 표 S27 (표적, ext 추이)")
    for k in tg:
        tr = [abs(float(He[it // every][k]) - lam[1]) / lam[1] for it in ITS]
        print(f"시드 {k}: Λ0/λ1 {L0b[k]:,.0f} (순위 {rb[k]}), e {' · '.join(pct(v) for v in tr)}, "
              f"자리 3 SF-2B {pct(b3[k]['e'])} MAC {b3[k]['mac']:.4f}")
    tr_c = [np.median([abs(float(He[it // every][k]) - lam[1]) / lam[1] for k in ctrl]) for it in ITS]
    print(f"대조 18 e 중앙값 {' · '.join(pct(v) for v in tr_c)}")
    print("SF-2B Λ0/λ1 상위 4: " + ", ".join(f"{k} {L0b[k]:,.0f}" for k in sorted(L0b, key=lambda k: -L0b[k])[:4]))
    print("-- 표 S28 (reinit, Λ0 상위 5와 표적 멤버)")
    for k in sorted(L0r, key=lambda k: -L0r[k])[:5] + tg:
        print(f"멤버 {k}: Λ0/λ1 {L0r[k]:,.0f} (순위 {rr[k]}), e {pct(rei[k]['e'])}, MAC {rei[k]['mac']:.4f}, "
              f"정확 {rei[k]['ok']}, e 순위 {sorted(rei, key=lambda j: -rei[j]['e']).index(k) + 1}")
    print(f"reinit Λ0/λ1 범위 {min(L0r.values()):,.0f}–{max(L0r.values()):,.0f}, 중앙값 {np.median(list(L0r.values())):,.0f}; "
          f"SF-2B {min(L0b.values()):,.0f}–{max(L0b.values()):,.0f}, 중앙값 {np.median(list(L0b.values())):,.0f}")
    if has(t_prop):
        pr = st.e39_cells(st.load(DATA, t_prop), 3, lam)
        Hp, _ = st._e39_hist(DATA, t_prop)
        Hb3, _ = st._e39_hist(DATA, run.e38_tag(s, "minus", 2))
        q0p = {k: float(Hp[0][k]) / lam[3] for k in pr}
        q0b = {k: float(Hb3[0][k]) / lam[3] for k in pr}
        rel = {k: abs(q0p[k] - q0b[k]) / q0b[k] for k in pr}
        c3 = [k for k in b3 if k not in tg]
        print("-- 표 6 (자리 3)")
        for lab, c in (("SF-2B", b3), ("prop", pr)):
            print(f"{lab:7s} 정확 {sum(v['ok'] for v in c.values())}/20, 표적 정확 {sum(c[k]['ok'] for k in tg)}/2, "
                  f"표적 e {', '.join(pct(c[k]['e']) for k in tg)}, 표적 MAC {', '.join(mac4(c[k]) for k in tg)}, "
                  f"전체 e 중앙값 {pct(np.median([v['e'] for v in c.values()]))}, 틀린 칸 {[k for k in c if not c[k]['ok']]}")
        print(f"새 실패(prop, 대조): {[k for k in c3 if b3[k]['ok'] and not pr[k]['ok']]}; "
              f"고친 대조: {[k for k in c3 if pr[k]['ok'] and not b3[k]['ok']]}; 시간 {hours(t_prop):.2f} h")
        print("출발 몫/λ3(사영 뒤, SF-2B → prop): " + ", ".join(f"{k} {q0b[k]:,.1f} → {q0p[k]:,.1f}" for k in tg)
              + f"; 20시드 상대차 최대 {max(rel.values()):.2e}, 중앙값 {np.median(list(rel.values())):.2e}")
        Hp_e = {k: [abs(float(Hp[r][k]) - lam[3]) / lam[3] for r in (len(Hp) // 3, 2 * len(Hp) // 3, len(Hp) - 1)]
                for k in tg}
        print("prop 표적 e 추이(1/3·2/3·끝): " + "; ".join(f"{k} {' · '.join(pct(v) for v in Hp_e[k])}" for k in tg))
    print()

# 사다리 꼬리 폭의 최댓값(두 형상, 조건마다) — 원고 Note S9의 8.1 × 10⁻⁶·8.8 × 10⁻⁶
for a in run.E39_ARMS:
    tags = [run.e39_tag(s, a) for s in ("lb05", "lb04") if has(run.e39_tag(s, a))]
    if tags:
        m = max(float(r["ladder_tail_spread"]) for t in tags for r in st.load(DATA, t))
        print(f"{a}: 사다리 꼬리 폭 최대 {m:.2e}")
