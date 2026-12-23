"""E38 사후 판독 B의 보조(판정 아님, 저장된 망 `p5_params_e38_lb04_m1.npz`이 있어야 한다): 초기화 난수가 바뀌어도 멤버 번호가 성질을 끌고 다니는가.

B3에서 m1(단계 난수 0)의 초기 감사 몫 Λ0 상위 멤버(18·12·5)와 m2(단계 난수 1) 초기 망이 저장 m1과 가장 많이 겹치는 멤버(12·18·5)가
같았다. 난수 0–5의 초기 망(lb04, minus 계열, 감사 격자)에서 멤버별 Λ0와 φ1 대용(E38 m1 멤버 0의 망, MAC(모드 1) 0.9999)과의 질량
겹침을 재어, 난수 사이 멤버 성질의 순위 상관을 본다.

실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_b_seeds.py > docs/paper4-p5/posthoc/e38_b_seeds.txt
"""
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.getcwd())
from eigen_benchmark.neural import p5_neural as p5n  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run, p5_exploit as ex  # noqa: E402

torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = "docs/_generated/data/paper4"
kw = run.e38_settings("lb04", "minus", 1, data_dir=D)
g = dict(kw["geometry"])
h = float(g["h"])
P, W = p5n.quadrature(tuple(int(v) for v in kw["audit_grid"]), dev, g)
nu, E, rho = float(g["nu"]), float(g["E"]), float(g["rho"])
m1 = ex.load_ensembles(f"{D}/p5_params_e38_lb04_m1.npz", "exact", "mc", 1, 20, 128, 5, dev, sector="minus", zmirror=h)[0]
rq = lambda X: torch.vmap(lambda s_: p5n.rq_from_state(s_, W, nu, E, rho))(X)          # noqa: E731
rows = {}
with torch.no_grad():
    U = torch.vmap(lambda p: p5n._state_one(p, m1.base, P, None, None, g))(m1.params)
    u0 = U[0]
    mu = torch.einsum("in,n,in->", u0[:3], W, u0[:3])
    for seed in range(6):
        ens = p5n.EnsembleVecMLP3D(20, 128, 5, seed=seed, device=dev, sector="minus", zmirror=h)
        S = torch.vmap(lambda p: p5n._state_one(p, ens.base, P, None, None, g))(ens.params)
        ms = torch.einsum("sin,n,in->s", S[:, :3], W, u0[:3])
        mac = (ms ** 2 / (torch.einsum("sin,n,sin->s", S[:, :3], W, S[:, :3]) * mu)).cpu().numpy()
        Sp = S - (ms / mu)[:, None, None] * u0[None]
        lam, lp = rq(S).cpu().numpy(), rq(Sp).cpu().numpy()
        rows[seed] = (lam, mac, lp)
        print(f"단계 난수 {seed}: Λ0 큰 순 {np.argsort(-lam)[:4].tolist()}(Λ0 {np.sort(lam)[::-1][:4].round(3).tolist()}), "
              f"φ1 대용과의 겹침 큰 순 {np.argsort(-mac)[:4].tolist()}({np.sort(mac)[::-1][:4].round(4).tolist()}), "
              f"사영 뒤 몫 큰 순 {np.argsort(-lp)[:4].tolist()}", flush=True)
print("\n난수 0과의 멤버별 순위 상관(Spearman):", flush=True)
for a in range(1, 6):
    print(f"- 난수 {a}: Λ0 {spearmanr(rows[a][0], rows[0][0])[0]:+.3f}, 겹침 {spearmanr(rows[a][1], rows[0][1])[0]:+.3f}, "
          f"난수 0의 Λ0 대 난수 {a}의 겹침 {spearmanr(rows[a][1], rows[0][0])[0]:+.3f}", flush=True)
