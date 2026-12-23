"""E38의 사후 판독 B1–B3(판정 아님 — 학습 없음). B1·B2와 이력은 커밋된 기록만으로 되고, m2의 초기 몫만 저장된 망(m1)을 읽는다.

B1. 병합 여유. 시드마다 두 계열 후보를 감사 Λ로 합친 앞 7개(자리 1–6 + 첫 탈락)에서 이웃한 두 후보의 상대 여유
    δ = (Λ_{k+1} − Λ_k)/Λ_k, 사다리 네 칸 각각의 여유(순서가 어느 칸에서든 뒤집히는가), 참조 간격 g = (λ*_{k+1} − λ*_k)/λ*_k,
    부호 있는 오차 Δ = (Λ − λ*_j)/λ*_j(j = 그 후보의 짝 모드), 순서가 맞았는가. SF-2B(E38)와 SF-B(E36).
B2. 스펙트럼 분해(기록의 `mac_ref`, FEM 모드 1–N과의 질량 MAC, N = 참조 모드 수 ≤ 10: lb05는 8). 짝 모드 j의 후보에서
        Λ − λ*_j = Σ_{i ≤ 10, i ≠ j} MAC_i (λ*_i − λ*_j)  +  ρ_r (Λ_r − λ*_j),   ρ_r = 1 − Σ_{i ≤ 10} MAC_i,
    앞 항 = 모드 1–10의 섞임(L), 뒤 항 = 모드 10 너머의 나머지(H). Λ_r = (Λ − Σ MAC_i λ*_i)/ρ_r. 근사다 — FEM 모드가 감사
    격자에서 정확히 질량 직교가 아니고 FEM·구적 오차가 ρ_r의 바닥을 이룬다(정확한 칸의 ρ_r이 그 바닥을 보여 준다).
B3. 학습 이력(`p5_hist_*`, 25회마다 감사 Λ). m1의 초기 감사 몫 Λ0(학습 전 망, 참조 없이 보이는 양)과 최종 e_λ의 관계,
    마지막 1/3의 감소, m2의 초기 몫(저장된 m1에 대한 정확 사영 뒤)이 m1의 오염을 물려받는지. 마지막 것은 m2 단계의 초기 망
    (단계 난수 0·1000 + 1)을 다시 만들어 사영 전후의 몫과 저장된 m1과의 질량 겹침을 잰다(torch).

실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_b.py > docs/paper4-p5/posthoc/e38_b.txt
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st, run_p5_neural as run  # noqa: E402

D = "docs/_generated/data/paper4"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "e38_b.json")
SHAPES = run.E38_STRUCTURES
ARMS = (("SF-2B", run.e38_tag), ("SF-B", run.e36_tag))
RES = {"B1": {}, "B2": {}, "B3": {}}


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def lam_of(s):
    return {int(k): float(v["lam_star"]) for k, v in run._reference(D, run.E36_REF[s]).items()}


def nseeds(s):
    return run.E36_SEEDS[s] or 20


def best(r):
    return int(np.argmax(r["mac_ref"])) + 1


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ── B1. 병합 여유 ─────────────────────────────────────────────────────────────────────────
print("# B1. 병합 여유 — 시드마다 감사 Λ로 합친 앞 7개(자리 1–6 + 첫 탈락)의 이웃 쌍", flush=True)
for s in SHAPES:
    lam = lam_of(s)
    gap = {k: (lam[k + 1] - lam[k]) / lam[k] for k in range(1, 7)}
    print(f"\n## {s}: 참조 상대 간격 g_k = (λ*_(k+1) − λ*_k)/λ*_k — "
          + ", ".join(f"{k}/{k + 1} {pct(gap[k], 1)}" for k in range(1, 7)), flush=True)
    RES["B1"][s] = {"gap": gap}
    for name, tag_of in ARMS:
        merged = st.e36_merge(st.e36_cands(D, s, tag_of=tag_of), m=7)
        rows = []
        for sd, items in merged.items():
            for k in range(1, len(items)):
                (ca, ja, ra), (cb, jb, rb) = items[k - 1], items[k]
                la, lb = float(ra["Lam"]), float(rb["Lam"])
                lada, ladb = np.array(ra["lam_ladder"], float), np.array(rb["lam_ladder"], float)
                ma, mb = best(ra), best(rb)
                da, db = (la - lam[ma]) / lam[ma], (lb - lam[mb]) / lam[mb]
                rows.append({"seed": sd, "k": k, "sectors": f"{ca[0]}{ja}/{cb[0]}{jb}", "cross": ca != cb,
                             "delta": (lb - la) / la, "delta_rungs": ((ladb - lada) / lada).tolist(),
                             "flip_on_rung": bool(np.any(ladb < lada)), "mode_a": ma, "mode_b": mb,
                             "D_a": da, "D_b": db, "order_ok": ma < mb, "pos_ok": ma == k})
        RES["B1"][s][name] = rows
        cross = [r for r in rows if r["cross"]]
        print(f"- {name}: 이웃 쌍 {len(rows)}개(계열 사이 {len(cross)}), 순서가 틀린 쌍 "
              f"{sum(not r['order_ok'] for r in rows)}, 어느 사다리 칸에서든 뒤집히는 쌍 {sum(r['flip_on_rung'] for r in rows)}",
              flush=True)
        for k in range(1, 7):
            rk = [r for r in rows if r["k"] == k]
            d = np.array([r["delta"] for r in rk])
            dd = np.array([max(abs(x - r["delta"]) for x in r["delta_rungs"]) for r in rk])
            bad = [r["seed"] for r in rk if not r["order_ok"]]
            print(f"  · 자리 {k}/{k + 1}: δ 중앙 {pct(np.median(d))} [최소 {pct(d.min())}, 최대 {pct(d.max())}], "
                  f"δ < 1% {int((d < 0.01).sum())}·< 2% {int((d < 0.02).sum())}·< 5% {int((d < 0.05).sum())}시드, "
                  f"사다리 칸 사이 δ 변화 최대 {dd.max():.1e}, 순서 틀림 시드 {bad}", flush=True)
        # 근접 쌍(참조 간격 < 10 %)은 시드별로 적는다
        for k in range(1, 7):
            if gap[k] >= 0.10:
                continue
            print(f"  · 근접 쌍 자리 {k}/{k + 1}(g = {pct(gap[k])}) 시드별: δ, 계열, 짝 모드, 상대 오차, 순서 조건(아래 모드의 절대 오차 − 위 모드의"
                  " 절대 오차가 두 모드의 간격보다 크면 뒤집힌다)",
                  flush=True)
            for r in sorted((r for r in rows if r["k"] == k), key=lambda r: r["delta"]):
                lam_a, lam_b = lam[r["mode_a"]], lam[r["mode_b"]]
                # 순서 조건: Δ_k λ*_k − Δ_(k+1) λ*_(k+1) < λ*_(k+1) − λ*_k 를 상대로 — 부호 있는 절대 오차의 차
                abs_diff = r["D_a"] * lam_a - r["D_b"] * lam_b
                lo_hi = abs_diff if r["mode_a"] < r["mode_b"] else -abs_diff
                gap_abs = lam[max(r["mode_a"], r["mode_b"])] - lam[min(r["mode_a"], r["mode_b"])]
                print(f"    시드 {r['seed']:2d} {r['sectors']:7s} δ {pct(r['delta'], 3):>8s}  모드 {r['mode_a']}/{r['mode_b']}"
                      f"  Δ {pct(r['D_a'])}/{pct(r['D_b'])}  (아래 모드 Λ−λ*) − (위 모드 Λ−λ*) {lo_hi:+.5f} 대 간격 {gap_abs:.5f}"
                      f"  {'맞음' if r['order_ok'] else '뒤집힘'}", flush=True)

# ── B2. 스펙트럼 분해(mac_ref) ───────────────────────────────────────────────────────────
print("\n# B2. 스펙트럼 분해 — 초과 Λ − λ*_j = L(모드 1–N의 섞임) + H(모드 N 너머), 기록의 mac_ref(감사 격자)로; N = 참조 모드 수", flush=True)
for s in SHAPES:
    lam = lam_of(s)
    nref = min(10, max(lam))
    lv = np.array([lam[i] for i in range(1, nref + 1)])
    out = {}
    for name, tag_of in ARMS:
        merged = st.e36_merge(st.e36_cands(D, s, tag_of=tag_of), m=6)
        cells = []
        for sd, items in merged.items():
            for k, (c, j, r) in enumerate(items, start=1):
                mac = np.array(r["mac_ref"], float)[:nref]
                mm = int(np.argmax(mac)) + 1
                L_ = float(np.sum(np.delete(mac * (lv - lam[mm]), mm - 1)))
                rho_r = float(1.0 - mac.sum())
                Lam = float(r["Lam"])
                H_ = (Lam - lam[mm]) - L_
                lam_r = (Lam - float(np.sum(mac * lv))) / rho_r if rho_r > 0 else float("nan")
                acc = st.e36_position_ok(r, k, lam) and float(r["ladder_tail_spread"]) <= 1e-3
                cells.append({"seed": sd, "pos": k, "sector": c, "stage": j, "mode": mm, "mac": float(mac[mm - 1]),
                              "e": (Lam - lam[mm]) / lam[mm], "L": L_ / lam[mm], "H": H_ / lam[mm], "rho_r": rho_r,
                              "lam_r_over_lam": lam_r / lam[mm], "lam_r_over_lamN": lam_r / lam[nref], "nref": nref, "ok": bool(acc),
                              "top_mix": sorted(((float(mac[i]), i + 1) for i in range(nref) if i != mm - 1), reverse=True)[:2]})
        out[name] = cells
        print(f"\n## {s} {name}", flush=True)
        for k in range(1, 7):
            ck = [c for c in cells if c["pos"] == k]
            good = [c for c in ck if c["ok"]]
            bad = [c for c in ck if not c["ok"]]

            def med(cs, f):
                return float(np.median([c[f] for c in cs])) if cs else float("nan")
            line = (f"- 자리 {k}: 정확 {len(good)}칸 — e_λ 중앙 {pct(med(good, 'e'))}, L {pct(med(good, 'L'))}, H {pct(med(good, 'H'))},"
                    f" ρ_r 중앙 {med(good, 'rho_r'):.1e}")
            print(line, flush=True)
            for c in sorted(bad, key=lambda c: -c["e"]):
                frac_h = c["H"] / c["e"] if c["e"] != 0 else float("nan")
                print(f"    틀린 칸 시드 {c['seed']:2d}(모드 {c['mode']}, MAC {c['mac']:.4f}): e_λ {pct(c['e'])} = L {pct(c['L'])}"
                      f" + H {pct(c['H'])}(H 몫 {frac_h:.2f}); ρ_r {c['rho_r']:.2e}, Λ_r/λ*_j {c['lam_r_over_lam']:.1f}"
                      f" = Λ_r/λ*_{nref} {c['lam_r_over_lamN']:.2f}; 큰 섞임 "
                      + ", ".join(f"모드 {i} {m:.1e}" for m, i in c["top_mix"]), flush=True)
    RES["B2"][s] = out

# ── B3. 학습 이력과 초기 몫 ───────────────────────────────────────────────────────────────
print("\n# B3. 학습 이력 — m1의 초기 감사 몫 Λ0와 최종 e_λ, 마지막 1/3의 감소, m2의 초기 몫", flush=True)


def hist(tag):
    z = np.load(f"{D}/p5_hist_{tag}.npz")
    k = [n for n in z.files if n != "snapshot_every"][0]
    return z[k], int(z["snapshot_every"])


for s in SHAPES:
    lam = lam_of(s)
    res = {}
    for name, tag_of in ARMS:
        H, every = hist(tag_of(s, "minus", 1))
        E = (H - lam[1]) / lam[1]
        n = H.shape[1]
        L0 = H[0]
        fin = E[-1]
        i13, i_end = 13332 // every, H.shape[0] - 1
        # 마지막 1/3의 감소: 학습률 마지막 구간(13,332회 이후) 처음 2,000회 창의 중앙 대 마지막 2,000회 창의 중앙
        w = 2000 // every
        a = np.median(E[i13:i13 + w], axis=0)
        b = np.median(E[i_end - w:i_end + 1], axis=0)
        rho = spearmanr(np.log10(L0), fin)[0]
        rk = np.argsort(-L0)
        fail = [sd for sd in range(n) if fin[sd] > 0.05]
        res[name] = {"L0": L0.tolist(), "e_final": fin.tolist(), "spearman_logL0_efinal": float(rho),
                     "rank_by_L0": rk.tolist(), "e_last_third_start": a.tolist(), "e_last_third_end": b.tolist(),
                     "fail_seeds_e": fail}
        print(f"\n## {s} {name} m1: Spearman ρ(log Λ0, 최종 e_λ) = {rho:+.3f}; Λ0/λ*_1 큰 순 "
              + ", ".join(f"{sd}({L0[sd] / lam[1]:.0f})" for sd in rk[:5])
              + f"; 최종 e_λ > 5 % 시드 {fail}(그 Λ0 순위 " + ", ".join(str(int(np.where(rk == sd)[0][0]) + 1) for sd in fail) + ")",
              flush=True)
        others = [sd for sd in range(n) if sd not in fail]
        print(f"  · 마지막 1/3(창 중앙) e_λ: 실패 시드 " + ", ".join(f"{sd} {pct(a[sd])}→{pct(b[sd])}" for sd in fail)
              + f"; 나머지 중앙 {pct(np.median(a[others]))}→{pct(np.median(b[others]))}"
              + f"(상대 감소 실패 {np.median([(a[sd] - b[sd]) / a[sd] for sd in fail]):.2f}, 나머지 "
              + f"{np.median((a[others] - b[others]) / a[others]):.2f})", flush=True)
    # E36과 E38(같은 초기 망, 다른 표본)의 최종 e_λ 시드 상관
    r2 = spearmanr(res["SF-2B"]["e_final"], res["SF-B"]["e_final"])[0]
    res["spearman_final_e38_e36"] = float(r2)
    print(f"  · 같은 초기 망·다른 표본(E36 대 E38)의 m1 최종 e_λ 시드 Spearman ρ = {r2:+.3f}", flush=True)
    RES["B3"][s] = res

# m2(자리 3)의 초기 몫: 저장된 m1에 대한 정확 사영이 m1의 오염을 물려주는가(torch)
print("\n## m2의 초기 몫 — m2 초기 망(단계 난수 1)을 다시 만들어 저장된 m1(E38)에 사영", flush=True)
import torch  # noqa: E402
from eigen_benchmark.neural import p5_neural as p5n  # noqa: E402
from eigen_benchmark.drivers import p5_exploit as ex  # noqa: E402

torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"
for s in SHAPES:
    lam = lam_of(s)
    kw = run.e38_settings(s, "minus", 2, data_dir=D)
    g = dict(kw["geometry"])
    h = float(g["h"])
    nu, E_, rho = float(g["nu"]), float(g["E"]), float(g["rho"])
    grid = tuple(int(v) for v in kw["audit_grid"])
    P, W = p5n.quadrature(grid, dev, g)
    ns = nseeds(s)
    with torch.no_grad():
        m1 = ex.load_ensembles(f"{D}/p5_params_{run.e38_tag(s, 'minus', 1)}.npz", "exact", "mc", 1, ns, 128, 5, dev,
                               sector="minus", zmirror=h)[0]
        U = torch.vmap(lambda p: p5n._state_one(p, m1.base, P, None, None, g))(m1.params)          # (n, 12, q)
        ini = p5n.EnsembleVecMLP3D(ns, 128, 5, seed=0 * 1000 + 1, device=dev, sector="minus", zmirror=h)
        S = torch.vmap(lambda p: p5n._state_one(p, ini.base, P, None, None, g))(ini.params)
        mass = lambda A, B_: rho * torch.einsum("sin,n,sin->s", A[:, :3], W, B_[:, :3])          # noqa: E731
        c = mass(S, U) / mass(U, U)
        Sp = S - c[:, None, None] * U
        rq = lambda X: torch.vmap(lambda f_: p5n.rq_from_state(f_, W, nu, E_, rho))(X)          # noqa: E731
        lam_raw, lam_proj, lam_u = rq(S).cpu().numpy(), rq(Sp).cpu().numpy(), rq(U).cpu().numpy()
        mac_su = (mass(S, U) ** 2 / (mass(S, S) * mass(U, U))).cpu().numpy()
    H2, _ = hist(run.e38_tag(s, "minus", 2))
    chk = float(np.max(np.abs(lam_proj - H2[0]) / H2[0]))
    e1 = (lam_u - lam[1]) / lam[1]
    rk = np.argsort(-lam_proj)
    r_e1 = spearmanr(lam_proj, e1)[0]
    r_raw = spearmanr(lam_proj, lam_raw)[0]
    r_mac = spearmanr(lam_proj, 1 - mac_su)[0]
    RES["B3"][s]["m2_init"] = {"lam_raw": lam_raw.tolist(), "lam_proj": lam_proj.tolist(), "mac_init_m1": mac_su.tolist(),
                               "e_m1": e1.tolist(), "check_vs_hist": chk, "spearman_proj_vs_e_m1": float(r_e1),
                               "spearman_proj_vs_raw": float(r_raw), "spearman_proj_vs_1mmac": float(r_mac)}
    print(f"- {s}: 다시 잰 사영 뒤 초기 몫 대 m2 이력 첫 값 상대차 최대 {chk:.1e}; 사영 뒤 초기 몫 큰 순 "
          + ", ".join(f"{sd}(Λ {lam_proj[sd]:.3g}, 사영 전 {lam_raw[sd]:.3g}, 겹침 MAC {mac_su[sd]:.4f}, m1 e_λ {pct(e1[sd])})"
                      for sd in rk[:4])
          + f"; Spearman(사영 뒤 몫, m1 e_λ) {r_e1:+.3f}, (사영 뒤, 사영 전) {r_raw:+.3f}, (사영 뒤, 1 − 겹침) {r_mac:+.3f}",
          flush=True)
    del m1, U, ini, S, Sp
    if dev == "cuda":
        torch.cuda.empty_cache()

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(jsonable(RES), f, ensure_ascii=False, indent=1)
print(f"\n저장 {os.path.basename(OUT)}", flush=True)
