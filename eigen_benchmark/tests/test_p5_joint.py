"""E37 — 공동 부분공간(블록) 신경 고유해석(`neural.p5_joint`)과 드라이버(`drivers.run_p5_joint`)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eigen_benchmark.drivers import run_p5_joint as rj  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402
from eigen_benchmark.neural import p5_joint as pj  # noqa: E402
from eigen_benchmark.neural import p5_neural as p5n  # noqa: E402

G_LB = {"kind": "L", "L": 1.0, "b": 0.2, "h": 0.1, "a": 0.5, "E": 1.0, "rho": 1.0, "nu": 0.29}


def _states(n_nets=3, n_seeds=2, n_pts=30, seed=0):
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(seed)
    pts, w = p5n.mc_quadrature(n_pts, rng, "cpu", G_LB)
    S = torch.stack([p5n.state_batch(p5n.EnsembleVecMLP3D(n_seeds, 8, 2, seed=10 + k, device="cpu"), pts, None, None,
                                     G_LB).detach() for k in range(n_nets)], 1)
    return S, w


def test_block_forms_are_the_pairwise_mass_and_energy_forms():
    S, w = _states()
    M, A = pj.block_forms(S, w, G_LB["nu"], 2.0, 3.0)
    for s_ in range(S.shape[0]):
        for k in range(S.shape[1]):
            for l_ in range(S.shape[1]):
                np.testing.assert_allclose(float(M[s_, k, l_]), 3.0 * float(p5n._mass_ip(S[s_, k], S[s_, l_], w)),
                                           rtol=1e-12)
                np.testing.assert_allclose(float(A[s_, k, l_]),
                                           float(p5n.energy_ip(S[s_, k], S[s_, l_], w, G_LB["nu"], 2.0)), rtol=1e-12)
    # 대각은 순차 풀이의 Rayleigh 몫과 같은 형식이다
    np.testing.assert_allclose(float(A[0, 1, 1] / M[0, 1, 1]),
                               float(p5n.rq_from_state(S[0, 1], w, G_LB["nu"], 2.0, 3.0)), rtol=1e-12)


def test_ritz_solves_the_pencil_and_the_trace_is_the_sum_of_ritz_values_invariant_to_mixing():
    S, w = _states()
    M, A = pj.block_forms(S, w, G_LB["nu"])
    vals, X = pj.ritz(M, A)
    assert torch.all(vals[:, 1:] >= vals[:, :-1])
    I = torch.eye(3, dtype=M.dtype).expand_as(M)
    np.testing.assert_allclose((X.mT @ M @ X).numpy(), I.numpy(), atol=1e-10)
    np.testing.assert_allclose((A @ X).numpy(), (M @ X @ torch.diag_embed(vals)).numpy(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(pj.trace_objective(M, A).numpy(), vals.sum(-1).numpy(), rtol=1e-10)
    T = torch.tensor([[1.0, 2.0, 0.0], [0.5, -1.0, 3.0], [0.0, 1.0, 1.0]], dtype=M.dtype)
    np.testing.assert_allclose(pj.trace_objective(T.T @ M @ T, T.T @ A @ T).numpy(),
                               pj.trace_objective(M, A).numpy(), rtol=1e-9)


BASE = dict(n_seeds=2, iters=6, width=8, depth=2, device="cpu", geometry=G_LB, audit_grid=(6, 4, 3),
            snapshot_every=2, mc_points=40, resample_every=1)


def test_the_joint_networks_start_from_the_sequential_stage_initializations():
    out = pj.solve_p5_joint(n_modes=3, **{**BASE, "iters": 0}, return_params=True)
    for k in range(3):
        ref = p5n.EnsembleVecMLP3D(2, 8, 2, seed=k, device="cpu")
        for name, v in ref.params.items():
            np.testing.assert_array_equal(out["params"][k][name], v.detach().numpy())


def test_a_joint_solve_returns_ascending_ritz_values_whose_shapes_have_those_quotients():
    out = pj.solve_p5_joint(n_modes=3, **BASE, check_grids=[(8, 4, 4), (10, 6, 4)])
    lam = out["lam"]
    assert lam.shape == (2, 3) and np.all(np.diff(lam, axis=1) >= 0) and np.all(np.isfinite(lam))
    assert out["hist"].shape == (4, 2, 3) and out["lam_ladder"].shape == (2, 3, 3)
    np.testing.assert_array_equal(out["lam_ladder"][:, :, 0], lam)
    # Ritz 형상은 감사 격자의 질량 내적에서 정규 직교다(Xᵀ M X = I, ρ = 1)
    pts, w = p5n.quadrature((6, 4, 3), "cpu", G_LB)
    assert len(out["shapes"]) == 3 and out["shapes"][0].shape == (2, 3, len(w))
    Phi = np.stack(out["shapes"], 1)                                    # (s, r, 3, n)
    gram = np.einsum("srin,n,sqin->srq", Phi, out["w"], Phi)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(3), gram.shape), atol=1e-9)
    assert out["arm"] == pj.JOINT_ARM and out["disclosure"]["n_networks_per_seed"] == 3
    # 학습이 자취를 줄인다(같은 초기 망과 표본열에서 0회와 비교)
    zero = pj.solve_p5_joint(n_modes=3, **{**BASE, "iters": 0})
    assert float(out["lam"].sum()) < float(zero["lam"].sum())


def test_joint_solves_refuse_settings_they_do_not_cover():
    with pytest.raises(ValueError):
        pj.solve_p5_joint(n_modes=2, **{**BASE, "mc_points": None})
    with pytest.raises(ValueError):
        pj.solve_p5_joint(n_modes=2, **{**BASE, "geometry": {"kind": "bilayer", "L": 1.0, "b": 0.2, "h": 0.1, "E": 1.0,
                                                              "E_top": 0.1, "rho": 1.0, "nu": 0.29}})


def test_joint_v2_writes_position_records_with_the_e36_readouts(tmp_path):
    from eigen_benchmark.drivers import run_p5
    d = str(tmp_path)
    run_p5.structure_reference("lq", G_LB, ladder=[(10, 2, 1), (20, 4, 2), (40, 8, 4)], n_modes=6,
                               cert_grid=(16, 8, 6), outdir=d)
    rj.joint_v2(outdir=d, tau=5.0, tag="lq_joint", geometry=G_LB, ref_name="p5_reference_lq", ref_level=(40, 8, 4),
                audit_grid=(16, 8, 6), check_grids=[(20, 10, 8), (24, 12, 10), (28, 14, 12)], mc_points=30,
                n_modes=3, n_seeds=2, quick=True, device="cpu", save_params=True, save_hist=True)
    recs = [json.loads(x) for x in open(f"{d}/p5_neural_lq_joint_records.jsonl", encoding="utf-8")]
    assert sorted((r["mode"], r["seed"]) for r in recs) == [(m, s) for m in (1, 2, 3) for s in (0, 1)]
    for r in recs:
        assert len(r["mac_ref"]) == 6 and 1 <= r["best_ref_mode"] <= 6 and -1.0 <= r["parity"] <= 1.0
        assert len(r["lam_ladder"]) == 4 and r["ladder_tail_spread"] >= 0 and r["arm"] == pj.JOINT_ARM
    by = {(r["seed"], r["mode"]): r["Lam"] for r in recs}
    assert all(by[(s, 1)] <= by[(s, 2)] <= by[(s, 3)] for s in (0, 1))
    man = json.load(open(f"{d}/manifest_p5_neural_lq_joint.json", encoding="utf-8"))
    assert man["driver"] == "run_p5_joint.joint_v2" and man["n_modes"] == 3 and man["seconds"] > 0
    z = np.load(f"{d}/p5_params_lq_joint.npz")
    assert any(k.startswith("joint_mc_n3_") for k in z.files)
    assert np.load(f"{d}/p5_hist_lq_joint.npz")["hist"].shape[1:] == (2, 3)


def test_e37_settings_follow_the_first_pass_settings_of_each_shape():
    k = rj.e37_settings("lb04")
    assert k["tag"] == "e37_lb04_joint" and k["mc_points"] == 1210 and k["audit_grid"] == (42, 12, 12)
    assert k["check_grids"] == list(run.E31_LB04_LADDER) and k["n_seeds"] == 10 and k["n_modes"] == 6
    n = rj.e37_settings("lb055h12")
    assert n["geometry"]["h"] == 0.12 and n["mc_points"] == 1318 and n["ref_name"] == "p5_reference_e36_lb055h12"
    with pytest.raises(ValueError):
        rj.e37_settings("lb05")


def test_e37_run_reads_the_e21_tau(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(rj, "joint_v2", lambda **kw: got.update(kw) or {"verdicts": {}})
    with pytest.raises(FileNotFoundError):
        rj.e37_run("lb045", outdir=str(tmp_path))
    (tmp_path / "manifest_p5_tau_e21_lbracket.json").write_text(json.dumps({"tau": 10.0}))
    rj.e37_run("lb045", outdir=str(tmp_path), device="cpu")
    assert got["tau"] == 10.0 and got["tag"] == "e37_lb045_joint" and got["mc_points"] == 1249


def test_e37_summary_scores_positions_like_e36():
    lam_ref = {1: 1.0, 2: 2.0, 3: 3.0}

    def rec(seed, mode, best, lam, spread=1e-5):
        mr = [0.0, 0.0, 0.0]
        mr[best - 1] = 0.99
        return {"seed": seed, "mode": mode, "Lam": lam, "mac_ref": mr, "best_ref_mode": best, "matched_mode": best,
                "mac": 0.99, "outcome": "spurious", "ladder_tail_spread": spread, "parity": 1.0}
    recs = [rec(0, 1, 1, 1.01), rec(0, 2, 2, 2.02), rec(0, 3, 3, 3.03),
            rec(1, 1, 1, 1.01), rec(1, 2, 3, 3.05), rec(1, 3, 2, 3.2)]
    out = rj.e37_summary(recs, lam_ref, m=3, seconds=7.0)
    j = out["joint"]
    assert j["complete_accurate_stable"] == 1 and j["accurate_by_position"] == {"1": 2, "2": 1, "3": 1}
    assert j["best_ref_mode_by_position"]["2"] == {"2": 1, "3": 1} and out["complete"] == {"0": True, "1": False}
    assert out["gpu_seconds"] == 7.0
