"""E39 prop — 자리 3의 대조 칸, 표적 칸의 학습 추이, 저장 m1 오차의 변화와 자리 3 오차의 변화의 시드 순위 상관.

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e39_prop_posthoc.py > docs/paper4-p5/posthoc/e39_prop_posthoc.txt
"""
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

DATA = "docs/_generated/data/paper4"
pct = lambda v: f"{100 * v:.2f}%"  # noqa: E731

for s in ("lb05", "lb04"):
    lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
    tg = list(run.E39_TARGET_SEEDS)
    b1 = st.e39_cells(st.load(DATA, run.e38_tag(s, "minus", 1)), 1, lam)
    b3 = st.e39_cells(st.load(DATA, run.e38_tag(s, "minus", 2)), 3, lam)
    ext = st.e39_cells(st.load(DATA, run.e39_tag(s, "ext")), 1, lam)
    pr = st.e39_cells(st.load(DATA, run.e39_tag(s, "prop")), 3, lam)
    ctrl = [k for k in b3 if k not in tg]
    print(f"===== {s}")
    print(f"자리 3 대조 18 e 중앙값 SF-2B {pct(np.median([b3[k]['e'] for k in ctrl]))}, "
          f"prop {pct(np.median([pr[k]['e'] for k in ctrl]))}; 최대 SF-2B {pct(max(b3[k]['e'] for k in ctrl))}, "
          f"prop {pct(max(pr[k]['e'] for k in ctrl))}")
    d = {k: pr[k]["e"] - b3[k]["e"] for k in b3}
    up = [k for k in ctrl if d[k] > 0]
    print(f"자리 3 대조 e 변화(prop − SF-2B): 오름 {len(up)}/18, 내림 {18 - len(up)}/18, "
          f"범위 {100 * min(d[k] for k in ctrl):+.2f}–{100 * max(d[k] for k in ctrl):+.2f} %p, "
          f"|상대 변화| 중앙값 {np.median([abs(d[k]) / b3[k]['e'] for k in ctrl]):.2f}")
    for k in sorted(b3):
        if b3[k]["ok"] != pr[k]["ok"] or k in tg:
            print(f"  시드 {k}: SF-2B {pct(b3[k]['e'])} ({'정확' if b3[k]['ok'] else '틀림'}) → prop {pct(pr[k]['e'])} "
                  f"({'정확' if pr[k]['ok'] else '틀림'}), MAC {b3[k]['mac']:.4f} → {pr[k]['mac']:.4f}; "
                  f"저장 m1 e {pct(b1[k]['e'])} → {pct(ext[k]['e'])}")
    d1 = [ext[k]["e"] - b1[k]["e"] for k in sorted(b1)]
    d3 = [d[k] for k in sorted(b1)]
    rho = spearmanr(d1, d3).correlation
    print(f"Spearman(저장 m1 e 변화, 자리 3 e 변화), 20시드: {rho:+.3f}")
    for lab, tag in (("SF-2B", run.e38_tag(s, "minus", 2)), ("prop", run.e39_tag(s, "prop"))):
        H, every = st._e39_hist(DATA, tag)
        rows = (len(H) // 3, 2 * len(H) // 3, len(H) - 1)
        tr = {k: [abs(float(H[r][k]) - lam[3]) / lam[3] for r in rows] for k in tg}
        trc = [np.median([abs(float(H[r][k]) - lam[3]) / lam[3] for k in ctrl]) for r in rows]
        print(f"{lab} 이력(반복 {', '.join(str(r * every) for r in rows)}): "
              + "; ".join(f"{k} {' · '.join(pct(v) for v in tr[k])}" for k in tg)
              + f"; 대조 중앙값 {' · '.join(pct(v) for v in trc)}")
    print()

# 사영 뒤 출발 몫(이력 첫 값, 등록 판독 3)의 순위와 대조 범위, 대조만의 순위 상관
print("===== 출발 몫/λ3 순위와 대조 18만의 상관")
for s in ("lb05", "lb04"):
    lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
    tg = list(run.E39_TARGET_SEEDS)
    b1 = st.e39_cells(st.load(DATA, run.e38_tag(s, "minus", 1)), 1, lam)
    b3 = st.e39_cells(st.load(DATA, run.e38_tag(s, "minus", 2)), 3, lam)
    ext = st.e39_cells(st.load(DATA, run.e39_tag(s, "ext")), 1, lam)
    pr = st.e39_cells(st.load(DATA, run.e39_tag(s, "prop")), 3, lam)
    ctrl = [k for k in b3 if k not in tg]
    for lab, tag in (("SF-2B", run.e38_tag(s, "minus", 2)), ("prop", run.e39_tag(s, "prop"))):
        H, _ = st._e39_hist(DATA, tag)
        q = {k: float(H[0][k]) / lam[3] for k in b3}
        order = sorted(q, key=lambda k: -q[k])
        print(f"{s} {lab}: 순위 1–4 " + ", ".join(f"{k} {q[k]:,.0f}" for k in order[:4])
              + f"; 대조 범위 {min(q[k] for k in ctrl):,.0f}–{max(q[k] for k in ctrl):,.0f}, "
              f"중앙값 {np.median([q[k] for k in ctrl]):,.0f}")
    d1 = [ext[k]["e"] - b1[k]["e"] for k in ctrl]
    d3 = [pr[k]["e"] - b3[k]["e"] for k in ctrl]
    print(f"{s} Spearman(저장 m1 e 변화, 자리 3 e 변화), 대조 18: {spearmanr(d1, d3).correlation:+.3f}")
