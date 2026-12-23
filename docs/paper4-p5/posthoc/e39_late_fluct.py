"""학습 끝 1,000회(스냅숏 25회마다, 41개)에서 감사 e_λ가 허용 오차(5%) 둘레에서 얼마나 흔들리는지 본다.

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e39_late_fluct.py > docs/paper4-p5/posthoc/e39_late_fluct.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

DATA = "docs/_generated/data/paper4"
TOL = 0.05
WIN = 1000

for s in ("lb05", "lb04"):
    lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
    print(f"===== {s}")
    for lab, tag, pos, end in (("SF-2B m1", run.e38_tag(s, "minus", 1), 1, 20000),
                               ("ext m1", run.e39_tag(s, "ext"), 1, 40000),
                               ("reinit m1", run.e39_tag(s, "reinit"), 1, 20000),
                               ("SF-2B m2", run.e38_tag(s, "minus", 2), 3, 20000),
                               ("prop m2", run.e39_tag(s, "prop"), 3, 20000)):
        H, every = st._e39_hist(DATA, tag)
        if (len(H) - 1) * every != end:
            raise ValueError(f"{tag}: 이력 끝 {(len(H) - 1) * every} ≠ {end}")
        rows = list(range((end - WIN) // every, end // every + 1))
        E = np.abs(np.asarray(H, float)[rows] - lam[pos]) / lam[pos]  # (스냅숏, 시드)
        fin = E[-1]
        print(f"-- {lab} (자리 {pos}, 스냅숏 {len(rows)}개, 반복 {end - WIN}–{end})")
        seeds = sorted(set([12, 18, 15]) | set(np.where((E > TOL).any(0) & (E <= TOL).any(0))[0].tolist()))
        for k in seeds:
            v = E[:, k]
            print(f"  시드 {k:2d}: 끝 {100 * fin[k]:.2f}%, 범위 {100 * v.min():.2f}–{100 * v.max():.2f}%, "
                  f"5% 이하 스냅숏 {int((v <= TOL).sum())}/{len(v)}")
        always_ok = int(((E <= TOL).all(0)).sum())
        always_bad = int(((E > TOL).all(0)).sum())
        cross = 20 - always_ok - always_bad
        print(f"  20시드: 늘 ≤5% {always_ok}, 늘 >5% {always_bad}, 넘나듦 {cross}; 끝 >5% {int((fin > TOL).sum())}")
    print()
