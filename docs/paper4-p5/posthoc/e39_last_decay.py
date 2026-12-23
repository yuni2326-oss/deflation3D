"""마지막 스냅숏이 흔들림의 아래쪽에 몰리는가 — 학습 끝 1,000회의 스냅숏 41개에서 감사 몫과 부정확 칸 수(SF, SF-2B, E39)를 센다.

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e39_last_decay.py > docs/paper4-p5/posthoc/e39_last_decay.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

DATA = "docs/_generated/data/paper4"
WIN = 1000


def window(tag, end):
    H, every = st._e39_hist(DATA, tag)
    H = np.asarray(H, float)
    if (len(H) - 1) * every != end:
        raise ValueError(f"{tag}: 이력 끝 {(len(H) - 1) * every} ≠ {end}")
    rows = list(range((end - WIN) // every, end // every + 1))
    return H[rows], every


def summary(lab, tag, end):
    W, every = window(tag, end)  # (41, 시드)
    n = W.shape[1]
    rank = (W[:-1] < W[-1]).sum(0)  # 마지막보다 낮은 앞 스냅숏 수(0 = 마지막이 최저)
    step = np.log(W[1:] / W[:-1])  # 스냅숏 사이 로그 변화(40, 시드)
    last, other = step[-1], step[:-1]
    print(f"{lab:28s} 시드 {n:2d} | 마지막이 최저 {int((rank == 0).sum()):2d}, 아래 3 안 {int((rank <= 2).sum()):2d}, "
          f"순위 중앙 {np.median(rank):4.1f}/40 | 마지막 간격 로그변화 중앙 {np.median(last):+.4f}, "
          f"앞 39 간격 중앙의 중앙 {np.median(np.median(other, 0)):+.4f}, 마지막 간격이 앞 39보다 작은 비율 중앙 "
          f"{np.median((other > last).mean(0)):.2f}")


print("== 20,000회 단계(세 번째 감소 19,998회, 끝 2회 전)")
for e in ("e38", "e36"):
    for s in ("lb05", "lb04", "lb055h12"):
        for sec, ks in (("m", (1, 2, 3, 4)), ("p", (1, 2, 3))):
            for k in ks:
                try:
                    summary(f"{e.upper()} {s} {sec}{k}", f"{e}_{s}_{sec}{k}", 20000)
                except FileNotFoundError:
                    pass
for s in ("lb05", "lb04"):
    summary(f"E39 {s} reinit m1", run.e39_tag(s, "reinit"), 20000)
    summary(f"E39 {s} prop m2", run.e39_tag(s, "prop"), 20000)

print()
print("== ext 40,000회(마지막 감소는 19,998회, 끝 근처에 감소 없음)")
for s in ("lb05", "lb04"):
    summary(f"E39 {s} ext m1 (끝 40,000)", run.e39_tag(s, "ext"), 40000)

print()
print("== ext의 20,000회 앞뒤: 감사 몫 / 19,975회 값(시드 중앙, 표적 12·18)")
for s in ("lb05", "lb04"):
    H, every = st._e39_hist(DATA, run.e39_tag(s, "ext"))
    H = np.asarray(H, float)
    its = [19900, 19950, 19975, 20000, 20025, 20050, 20100, 20250, 20500, 21000, 22000]
    base = H[19975 // every]
    r = np.array([H[t // every] / base for t in its])  # (반복, 시드)
    print(f"{s} 반복   " + " ".join(f"{t:>7d}" for t in its))
    print(f"{s} 중앙   " + " ".join(f"{v:7.4f}" for v in np.median(r, 1)))
    for sd in (12, 18):
        print(f"{s} 시드{sd:2d} " + " ".join(f"{v:7.4f}" for v in r[:, sd]))

print()
print("== 스냅숏마다 허용 오차(e_λ ≤ 5%) 안 칸 수 — 앞 40개(최소/중앙/최대), 19,975회(바로 앞), 마지막")
for s in ("lb05", "lb04", "lb055h12"):
    if s not in run.E36_REF:
        continue
    lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
    rows = [(f"E36 {s} m1", f"e36_{s}_m1", 1, 20000), (f"E38 {s} m1", run.e38_tag(s, "minus", 1), 1, 20000),
            (f"E36 {s} m2", f"e36_{s}_m2", 3, 20000), (f"E38 {s} m2", run.e38_tag(s, "minus", 2), 3, 20000)]
    if s in ("lb05", "lb04"):
        rows += [(f"E39 {s} reinit m1", run.e39_tag(s, "reinit"), 1, 20000),
                 (f"E39 {s} prop m2", run.e39_tag(s, "prop"), 3, 20000),
                 (f"E39 {s} ext m1 (끝 40,000)", run.e39_tag(s, "ext"), 1, 40000)]
    for lab, tag, pos, end in rows:
        W, every = window(tag, end)
        E = np.abs(W - lam[pos]) / lam[pos]
        c = (E <= 0.05).sum(1)  # 스냅숏마다 칸 수
        prev = c[:-1]
        print(f"{lab:28s} 자리 {pos} 시드 {E.shape[1]:2d} | 앞 40개 {prev.min():2d}/{int(np.median(prev)):2d}/{prev.max():2d}, "
              f"바로 앞 {c[-2]:2d}, 마지막 {c[-1]:2d} | 마지막보다 많은 앞 스냅숏 {int((prev > c[-1]).sum())}, "
              f"같은 {int((prev == c[-1]).sum())}")

print()
print("== 자리 1–5(m1·p1·m2·p2·m3, 합친 문자열 -+-+--) 부정확 칸 수(e_λ > 5%만), 세 형상 합 — 스냅숏마다")
POS = {"m1": 1, "p1": 2, "m2": 3, "p2": 4, "m3": 5}
tot = {}
for e in ("e36", "e38"):
    acc = None
    per = {}
    for s in ("lb05", "lb04", "lb055h12"):
        lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
        for st_, pos in POS.items():
            W, every = window(f"{e}_{s}_{st_}", 20000)
            bad = (np.abs(W - lam[pos]) / lam[pos] > 0.05).sum(1)  # (41,)
            per[(s, pos)] = bad
            acc = bad if acc is None else acc + bad
    tot[e] = acc
    prev = acc[:-1]
    print(f"{e.upper()} 합: 앞 40개 최소/중앙/최대 {prev.min()}/{np.median(prev):.1f}/{prev.max()}, 바로 앞 {acc[-2]}, 마지막 {acc[-1]}"
          f" | 마지막보다 적은 앞 스냅숏 {int((prev < acc[-1]).sum())}")
    for pos in range(1, 6):
        b = sum(per[(s, pos)] for s in ("lb05", "lb04", "lb055h12"))
        print(f"   자리 {pos}: 앞 40개 {b[:-1].min()}/{np.median(b[:-1]):.1f}/{b[:-1].max()}, 마지막 {b[-1]}")
d = tot["e36"] - tot["e38"]
print(f"차(SF − SF-2B): 앞 40개 최소/중앙/최대 {d[:-1].min()}/{np.median(d[:-1]):.1f}/{d[:-1].max()}, 마지막 {d[-1]}; "
      f"SF-2B ≤ 14인 스냅숏 {int((tot['e38'] <= 14).sum())}/41")
d41 = tot["e36"] - tot["e38"]
print(f"41개 전부: SF {tot['e36'].min()}–{tot['e36'].max()}, SF-2B {tot['e38'].min()}–{tot['e38'].max()}, "
      f"차 {d41.min()}–{d41.max()} 중앙 {np.median(d41):.1f}")

print()
print("== 자리 1–5에서 41개 스냅숏 사이로 허용 오차를 넘나든 칸 수(세 형상 합, 칸 = 시드 × 자리)")
for e in ("e36", "e38"):
    n_cross = n_cells = 0
    for s in ("lb05", "lb04", "lb055h12"):
        lam = {int(k): float(v["lam_star"]) for k, v in run._reference(DATA, run.E36_REF[s]).items()}
        for st_, pos in POS.items():
            W, every = window(f"{e}_{s}_{st_}", 20000)
            bad = np.abs(W - lam[pos]) / lam[pos] > 0.05
            n_cross += int((bad.any(0) & ~bad.all(0)).sum())
            n_cells += bad.shape[1]
    print(f"{e.upper()}: 넘나든 칸 {n_cross}/{n_cells}")

print()
print("== 단계마다 시드 중앙 로그변화: 마지막 25회 간격이 마지막 1,000회의 40 간격 중 몇 번째로 큰 감소인가(1 = 가장 큰 감소)")
ranks = []
for e in ("e36", "e38"):
    for s in ("lb05", "lb04", "lb055h12"):
        for sec, ks in (("m", (1, 2, 3, 4)), ("p", (1, 2, 3))):
            for k in ks:
                W, every = window(f"{e}_{s}_{sec}{k}", 20000)
                med = np.median(np.log(W[1:] / W[:-1]), 1)  # (40,) 간격마다 시드 중앙
                ranks.append(int((med < med[-1]).sum()) + 1)
ranks = np.array(ranks)
print(f"단계 {len(ranks)}개: 1위 {int((ranks == 1).sum())}, 3위 안 {int((ranks <= 3).sum())}, 5위 안 {int((ranks <= 5).sum())}, "
      f"중앙 순위 {np.median(ranks):.1f}/40 (우연이면 1위 기대 {len(ranks) / 40:.1f}개)")
for s in ("lb05", "lb04"):
    W, every = window(run.e39_tag(s, "ext"), 40000)
    med = np.median(np.log(W[1:] / W[:-1]), 1)
    print(f"ext {s} 끝 40,000(감소 없음): 마지막 간격 순위 {int((med < med[-1]).sum()) + 1}/40")

print()
r = tot["e38"] / tot["e36"]
print(f"같은 반복의 SF-2B/SF 비: 최소 {r.min():.2f} 중앙 {np.median(r):.2f} 최대 {r.max():.2f}; SF-2B ≤ SF/2인 스냅숏 {int((2 * tot['e38'] <= tot['e36']).sum())}/41"
      f" (그 반복: {[int(20000 - 1000 + 25 * i) for i in np.where(2 * tot['e38'] <= tot['e36'])[0]]})")
