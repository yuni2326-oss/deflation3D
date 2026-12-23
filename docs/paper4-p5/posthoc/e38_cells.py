"""합친 자리 1–6에서 SF-2B(E38)와 SF(E36) 가운데 어느 쪽이든 정확·안정하지 않은 칸을 시드별로 적는다(e_λ, MAC, 안정).

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_cells.py > docs/paper4-p5/posthoc/e38_cells.txt
"""
import os
import sys

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

DATA = "docs/_generated/data/paper4"


def cell(r, i, lam_ref):
    mr = r.get("mac_ref")
    mac = float(mr[i - 1]) if mr is not None and len(mr) >= i else (float(r["mac"]) if int(r["matched_mode"]) == i else 0.0)
    e = abs(st._lam_of(r) - lam_ref[i]) / lam_ref[i]
    ok = st.e36_position_ok(r, i, lam_ref)
    return ok, ok and st._stable(r), e, mac, int(r.get("best_ref_mode", r["matched_mode"]))


for s in run.E38_STRUCTURES:
    ref = run._reference(DATA, run.E36_REF[s])
    lam_ref = {int(k): float(v["lam_star"]) for k, v in ref.items()}
    new = {sd: [(c, k, r) for c, k, r in v] for sd, v in st.e36_merge(st.e36_cands(DATA, s, tag_of=run.e38_tag)).items()}
    old = {sd: [(c, k, r) for c, k, r in v] for sd, v in st.e36_merge(st.e36_cands(DATA, s)).items()}
    print(f"== {s} (시드 {len(new)})")
    print("  자리별 정확 / 정확·안정  SF-2B:", [sum(cell(new[sd][i][2], i + 1, lam_ref)[0] for sd in new) for i in range(6)],
          "/", [sum(cell(new[sd][i][2], i + 1, lam_ref)[1] for sd in new) for i in range(6)])
    print("                          E36  :", [sum(cell(old[sd][i][2], i + 1, lam_ref)[0] for sd in old) for i in range(6)],
          "/", [sum(cell(old[sd][i][2], i + 1, lam_ref)[1] for sd in old) for i in range(6)])
    for i in range(1, 7):
        rows = []
        for sd in sorted(new):
            a, b = cell(new[sd][i - 1][2], i, lam_ref), cell(old[sd][i - 1][2], i, lam_ref)
            if not (a[1] and b[1]):
                tag = lambda x: ("정확·안정" if x[1] else "정확·불안정" if x[0] else "틀림")
                rows.append(f"{sd}: SF-2B {tag(a)} e_λ {100 * a[2]:.1f}% MAC {a[3]:.3f} 모드 {a[4]} | "
                            f"E36 {tag(b)} e_λ {100 * b[2]:.1f}% MAC {b[3]:.3f} 모드 {b[4]}")
        if rows:
            print(f"  자리 {i}:")
            for x in rows:
                print("    " + x)
    print()
