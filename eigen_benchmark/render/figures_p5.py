"""P5 원고 그림 — CSV·JSONL → PNG. 계산은 하지 않는다.

`render/figures.py`와 같은 규약이다: import 시점에 Agg 강제, 축 라벨은 영문,
저장은 `docs/_generated/fig/paper4/`에 `p5_` 접두로(2026-10-02까지 `fig/paper2/`).

**색은 마지막에 정한다.** 형태를 먼저 고르고(벽 그림은 식별 + 불확실도라 구간 점도표,
사다리 그림은 연속축 위의 두 부류라 로그-로그 선도), 색은 검증된 범주형 팔레트에서
고정 순서로 배정했다. arm 다섯은 슬롯 1–5이고 (a″)를 (a′) 위에 두는 행 순서로 검증했다
(worst adjacent ΔE 9.1 protan / 22.9 normal; (a″)를 (a′) 아래에 두면 주황–분홍이 12.9로
정상시 하한 15를 못 넘는다). 인쇄·흑백을 위해 색에만 의존하지 않는다 — 벽 그림은 마커 모양,
사다리 그림은 실선/파선, 전이 그림은 흑백 모양만으로 같은 정보를 싣는다.

**3D 도감(`fig_modes3d`)은 FEM을 풀지 않는다.** 형상과 성격은 `run_p5.mode_atlas`가 참조
사다리 최상단에서 풀어 쓴 산출물을 읽는다. 색은 변위 크기가 아니라 **지배 성분 부류**다 —
형상은 기하가 이미 보이고, 원고의 논지(성분 공유)는 부류가 싣기 때문이다. 부류 색은 arm
슬롯과 겹치지 않도록 슬롯 7(보라)·6(초록)을 쓰며 전 쌍 검증을 통과했다(ΔE 27.9 deutan).
그림 1 확장(2026-10-09)은 L-브래킷의 x-지배 모드에 빨강(#e34948)을 더한다. 세 색 전 쌍 검증은 정상시
최악 ΔE 33.1로 통과하지만 빨강↔초록의 protan ΔE가 7.2로 6–8 하한대라, 칸마다 성격 라벨(예: "axial (x)")을
글자로 직접 다는 것이 보조 부호다.

**두 실패 그림(`m_fig_two_failures`)의 (c)·(d)는 예외로 변위 크기를 칠한다** — FEM 후처리처럼(순차 지각 균일 viridis, 칸마다 최대로
정규화) 그리고, 그 칸의 논지인 운동 방향은 두 점의 양방향 화살표와 글자("moves normal to the plate"/"moves in the plate
plane")가 싣는다 — "out-of-plane"은 (b)에서 변형률 에너지의 몫이라 운동에는 쓰지 않는다.
"""
from __future__ import annotations

import csv
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe      # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib import colormaps         # noqa: E402
from matplotlib.cm import ScalarMappable   # noqa: E402
from matplotlib.colors import Normalize, to_rgb     # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch   # noqa: E402
from matplotlib.transforms import Affine2D   # noqa: E402
from mpl_toolkits.mplot3d import proj3d   # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection   # noqa: E402

from .. import metrics as mt             # noqa: E402
from ..drivers import manifest           # noqa: E402

DATA_DIR = os.path.join("docs", "_generated", "data", "paper4")
FIG_DIR = os.path.join("docs", "_generated", "fig", "paper4")

# 검증된 범주형 팔레트(고정 순서, 순환 금지). 슬롯 1–4.
C_DIAG, C_EXACT, C_QR, C_FIXED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
C_REORTH = "#e87ba4"                      # 슬롯 5 — (a″), E11
C_SLOT6 = "#008300"                       # 슬롯 6 — 그림 6(c)의 원좌표 Fourier
C_ZDOM, C_YDOM, C_XDOM = "#4a3aa7", "#008300", "#e34948"   # 도감의 성분 부류
INK, INK_MUTED = "#0b0b0b", "#52514e"
BAND, CLAMP, CLAMP_EDGE, OUTLINE = "#e1e0d9", "#6f6d68", "#3b3a37", "#9a9892"
LADDER_RESOLVED = 1e-3

# 그림 2가 읽는 네 구적 차수. 두 실행의 망이 비트 동일이라 한 함수의 수렴 연구가 된다.
LADDER_POINTS = (5400, 12000, 43200, 96000)

# 지금 원고의 그림과 원고에 놓이는 폭(in) — 본문 174 mm, 보충 자료 6.0 in(`md2docx.py`).
PLACED_WIDTH_IN = {"p5m_fig_two_failures": 6.85, "p5m_fig_pipeline": 6.85, "p5m_fig_algebra": 6.85,
                   "p5m_fig_sectors": 6.85, "p5m_fig_order_check": 6.85,
                   "p5m_fig_modes3d_plain": 6.0, "p5_fig_stage6": 6.0}
# 저장 dpi. 원고 그림은 놓인 폭에서 600 dpi를 넘어야 한다(combination art). 여백을 자르고 저장해 파일의 폭이 놓이는 폭보다
# 좁을 수 있으므로(그림 2: 6.12 in → 6.85 in에서 672 dpi가 필요하다) 720으로 둔다. 지난 판에만 쓰는 그림은 300 그대로다.
PLACED_DPI, EARLIER_DPI = 720, 300


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, name)
    dpi = PLACED_DPI if os.path.splitext(name)[0] in PLACED_WIDTH_IN else EARLIER_DPI
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _jsonl(data_dir, name):
    with open(os.path.join(data_dir, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _deep(records, arm=None, cond=None):
    return [r for r in records
            if (arm is None or arm in r["arm"])
            and (cond is None or r["condition"] == cond)
            and r["mode"] >= 4]


def _spread(vals):
    """사다리 끝 세 칸의 상대 폭(원고 Eq. 5)."""
    tail = vals[-3:]
    return (max(tail) - min(tail)) / abs(tail[-1])


ARM_DIAG = "p5_neural_3d[diagonal projection]"
ARM_EXACT = "p5_neural_3d[exact projection]"
ARM_QR = "p5_neural_3d[qr projection]"
ARM_REORTH = "p5_neural_3d[reorth diagonal projection]"


def _cells(records, arm, cond):
    """arm 이름은 **완전일치**로 고른다 — "diagonal"은 "reorth diagonal"의 부분문자열이다."""
    return [r for r in records if r["arm"] == arm and r["condition"] == cond
            and r["mode"] >= 4]


def fig_wall(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """모드 4–6 성공률과 Wilson 구간 — (a) 사전등록 채점, (b) 사다리 필터.

    막대가 아니라 **구간 점도표**다. 읽어야 할 것이 높이가 아니라 구간의 서로소 여부이고,
    막대는 0/60을 아무것도 없는 것으로 그려 버린다. (a″)는 E11 실행이며 자체 사다리를
    가진다. 본실험 네 조건의 사다리는 비트 동일 재측정(E7·E6)에서 온다."""
    main = _jsonl(data_dir, "p5_neural_v2_records.jsonl")
    e11 = _jsonl(data_dir, "p5_neural_e11_reorth_diag_records.jsonl")
    lad = {}
    for f in ("p5_neural_e7_ladder_a_records.jsonl",
              "p5_neural_e7_ladder_b_records.jsonl",
              "p5_neural_e6_budget_ladder_records.jsonl"):
        for r in _jsonl(data_dir, f):
            lad[(r["arm"], r["condition"], r["mode"], r["seed"])] = r
    lad = list(lad.values()) + e11

    # 행 순서 = 검증된 인접 순서. (a″)를 (a′) 바로 위에 둔다.
    arms = [(ARM_REORTH, "resampled", "(a″) Re-orth. diagonal", C_REORTH, "P", e11),
            (ARM_DIAG, "resampled", "(a′) Diagonal", C_DIAG, "o", main),
            (ARM_EXACT, "resampled", "(b) Exact", C_EXACT, "s", main),
            (ARM_QR, "resampled", "(b′) QR", C_QR, "^", main),
            (ARM_EXACT, "fixed_audit", "(b) Fixed grid", C_FIXED, "D", main)]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.55), sharey=True)
    for ax, mode in zip(axes, ("pre", "filtered")):
        for i, (arm, cond, label, color, marker, recs) in enumerate(arms):
            if mode == "pre":
                cells = _cells(recs, arm, cond)
            else:
                cells = [r for r in _cells(lad, arm, cond)
                         if r.get("ladder_tail_spread") is not None
                         and r["ladder_tail_spread"] <= LADDER_RESOLVED]
            n = len(cells)
            k = sum(1 for r in cells if r["outcome"] == "correct")
            lo, hi = mt.wilson(k, n) if n else (0.0, 0.0)
            y = len(arms) - 1 - i
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round",
                    zorder=2)
            ax.plot([k / n if n else 0], [y], marker=marker, ms=9, color=color,
                    markeredgecolor="white", markeredgewidth=1.6, zorder=3)
            ax.text(hi + 0.025, y, f"{k}/{n}", va="center", ha="left",
                    fontsize=8.5, color=INK)
        ax.set_xlim(-0.04, 1.06)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([a[2] for a in arms][::-1], fontsize=9)
        ax.set_xlabel("Correct fraction, modes 4–6", fontsize=9)
        ax.set_title("(a) Prespecified scoring" if mode == "pre"
                     else "(b) Restricted to stable cells",
                     fontsize=9.5, color=INK, pad=7)
        ax.tick_params(axis="x", labelsize=8.5, colors=INK_MUTED, length=3)
        ax.tick_params(axis="y", length=0, labelsize=9, colors=INK)
        ax.grid(axis="x", color="#e6e6e3", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cfcfca")
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_wall.png")


def fig_ladder(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """모드 4의 구적 수렴 — (a) 차수에 따른 Λ, (b) 판정이 쓰는 꼬리 폭.

    두 실행(감사 (30,15,12)와 (60,30,24))의 훈련 격자 Λ가 비트 동일이므로 같은 함수를
    네 차수에서 잰 것이 된다.

    (a)는 Λ를 참조로 나눠 그린다 — 원값으로 그리면 해상 셀 아홉이 참조선과 겹쳐
    구별되지 않고 주석이 데이터선을 가린다. (b)는 판정이 실제로 읽는 양을 직접 보인다.
    (a)만으로는 해상 셀이 한 줄로 뭉쳐 "얼마나 잘 수렴했는지"가 보이지 않기 때문이다.
    색과 **선종류·마커**가 같은 이분을 이중으로 싣는다(흑백 인쇄)."""
    a = {r["seed"]: r for r in _jsonl(data_dir, "p5_neural_e2_qr_records.jsonl")
         if r["mode"] == 4}
    b = {r["seed"]: r for r in
         _jsonl(data_dir, "p5_neural_e4_audit_x2_records.jsonl") if r["mode"] == 4}
    lam_ref = float(a[0]["Lam_ref"])

    cells = []
    for s_ in sorted(a):
        vals = [a[s_]["Lam"], a[s_]["Lam_check"], b[s_]["Lam"], b[s_]["Lam_check"]]
        cells.append((s_, vals, _spread(vals)))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})

    n_res = sum(1 for _, _, sp in cells if sp <= LADDER_RESOLVED)
    for _, vals, sp in cells:
        res = sp <= LADDER_RESOLVED
        ax1.plot(LADDER_POINTS, [v / lam_ref for v in vals],
                 color=C_QR if res else C_EXACT, ls="-" if res else "--",
                 lw=1.6, alpha=0.85, marker="o" if res else "^", ms=4.5,
                 markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    ax1.axhline(1.0, color=INK_MUTED, lw=1.0, ls=":", zorder=2)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xticks(LADDER_POINTS)
    ax1.set_xticklabels([f"{p:,}" for p in LADDER_POINTS])
    ax1.set_xlabel("Quadrature points", fontsize=9)
    ax1.set_ylabel("Λ / Λ*", fontsize=9)
    ax1.set_title("(a) Eigenvalue across four orders", fontsize=9.5, color=INK, pad=7)
    handles = [plt.Line2D([], [], color=C_QR, ls="-", marker="o", ms=4.5, lw=1.6,
                          label=f"Stable ({n_res})"),
               plt.Line2D([], [], color=C_EXACT, ls="--", marker="^", ms=4.5, lw=1.6,
                          label=f"Unstable ({len(cells) - n_res})")]
    ax1.legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left")

    order = sorted(cells, key=lambda c: c[2])
    for i, (_, _, sp) in enumerate(order):
        res = sp <= LADDER_RESOLVED
        ax2.plot([i], [sp], marker="o" if res else "^", ms=7,
                 color=C_QR if res else C_EXACT, markeredgecolor="white",
                 markeredgewidth=1.2, ls="none", zorder=3)
    ax2.axhline(LADDER_RESOLVED, color=INK_MUTED, lw=1.2, ls="--", zorder=2)
    ax2.text(len(order) - 0.4, LADDER_RESOLVED * 1.6, "Stability threshold 10⁻³",
             fontsize=8, color=INK_MUTED, ha="right")
    ax2.set_yscale("log")
    ax2.set_xlabel("Cells, ordered by tail spread", fontsize=9)
    ax2.set_ylabel("Ladder tail spread s", fontsize=9)
    ax2.set_title("(b) Ladder tail spread per cell", fontsize=9.5, color=INK, pad=7)
    ax2.set_xticks([])

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8.5, colors=INK_MUTED, length=3)
        ax.grid(color="#e6e6e3", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#cfcfca")
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_ladder.png")


# ─────────────────────────────────────────────────────────────────────────────
# 그림 — 세 구조의 참조 모드형상(3D)
# ─────────────────────────────────────────────────────────────────────────────

ATLAS = (("baseline", "Baseline", "clamped–free", "h/L = 0.04", "p5_neural_v2.csv", "e14base"),
         ("e13a_thick", "Thick block", "clamped–free", "h/L = 0.10", "p5_neural_e13a_thick.csv", "e14a"),
         ("e13b_clamped2", "C–C block", "clamped–clamped", "h/L = 0.04",
          "p5_neural_e13b_clamped2.csv", "e14b"),
         ("e21_lbracket", "L-bracket", "clamped–free", "re-entrant corner",
          "p5_neural_e21lb_diag.csv", "e21lb_diag"),
         ("e22_bilayer", "Two layers", "clamped–free", r"$E_\mathrm{top}/E$ = 0.1",
          "p5_neural_e22bi_diag.csv", "e22bi_diag"),
         ("e25_tbracket", "T-bracket", "clamped–free", "flange at free end",
          "p5_neural_e25tb_diag.csv", "e25tb_diag"))
# 상자 밖 두 구조(그림 1 확장, 2026-10-09)는 구조마다 따로 쓴 도감을 읽는다(`run_p5.extra_atlas`).
# 기존 세 행의 산출물(`p5_mode_shapes.csv`·`p5_mode_character.json`)은 그대로다.
ATLAS_EXTRA = ("e21_lbracket", "e22_bilayer", "e25_tbracket")
ATLAS_ROW_LIMITS = {"e21_lbracket": ((-0.04, 1.04), (-0.12, 0.82), (-0.12, 0.22)),
                    "e25_tbracket": ((-0.04, 1.04), (-0.37, 0.57), (-0.12, 0.22))}
ATLAS_ROW_HEIGHT = {"e21_lbracket": 1.25, "e25_tbracket": 1.25}   # 행 높이(기존 행 = 1)
ATLAS_ROW_ZOOM = {"e21_lbracket": 1.05, "e25_tbracket": 1.05}     # 기존 행은 1.42 — 칸을 넘치지 않게 줄인다
ATLAS_ROW_VIEW = {"e21_lbracket": (40, -60), "e25_tbracket": (40, -60)}   # 위에서 보아 평면 모양이 보이게
ATLAS_ROW_IN = 1.372                             # 기존 행 높이(인치) — 세 행 판의 4.45 in에서
# L-브래킷 블록(팔1·모서리·팔2)끼리 맞닿은 면은 안쪽 면이라 그리지 않는다.
L_INNER_FACES = ({"x1"}, {"x0", "y1"}, {"y0"})
T_INNER_FACES = ({"x1"}, {"x0", "y0", "y1"}, {"y1"}, {"y0"})     # 줄기·접합·날개(−)·날개(+), t_blocks 순서
ATLAS_AMP = 0.08                 # 최대 변위를 길이의 8 %로(모드는 임의 정규화)
ATLAS_VIEW = (24, -60)           # (고도각, 방위각), 정사영
ATLAS_LIMITS = ((-0.04, 1.04), (-0.12, 0.32), (-0.12, 0.22))
ATLAS_LIGHT = (-0.35, -0.55, 1.0)


def predicted_wall(dominants) -> int | None:
    """성분 공유 규칙: 저장 집합에 지배 성분을 공유하는 쌍이 처음 생기는 단계 k*의 다음 모드.
    E13 예측(2026-09-24, 49460de)이 쓴 규칙이다."""
    for k in range(2, len(dominants) + 1):
        if len(set(dominants[:k])) < k:
            return k + 1
    return None


def _read_csv(data_dir, name):
    with open(os.path.join(data_dir, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _diag_counts(data_dir, name):
    """대각 arm 모드 1–6의 correct. 파일이 아직 없으면(E25 실행 전) None — 그림은 칸에 "–"를 쓴다."""
    if not os.path.exists(os.path.join(data_dir, name)):
        return None
    rows = [r for r in _read_csv(data_dir, name)
            if r["arm"] == ARM_DIAG and r["condition"] == "resampled"]
    out = {int(r["mode"]): int(r["correct"]) for r in rows}
    if sorted(out) != list(range(1, 7)):
        raise ValueError(f"{name}: 대각 arm 모드 1–6이 아니다: {sorted(out)}")
    return out


def _span_medians(data_dir, tag):
    if not os.path.exists(os.path.join(data_dir, f"p5_span_per_seed_{tag}.csv")):
        return None
    rows = _read_csv(data_dir, f"p5_span_per_seed_{tag}.csv")
    return {k: float(np.median([float(r["max_offdiag"]) for r in rows if int(r["k"]) == k]))
            for k in (2, 3)}


def _block_faces(P, skip=frozenset()):
    """구조점 (nx, ny, nz, 3)의 경계면을 사각형 목록으로. `skip`의 면("x0", "x1", "y0", "y1")은
    뺀다 — 다중 블록에서 블록끼리 맞닿은 안쪽 면이다. 기본값이면 기존 순서 그대로다."""
    nx, ny, nz, _ = P.shape
    F = []
    for k in (0, nz - 1):
        for i in range(nx - 1):
            for j in range(ny - 1):
                F.append([P[i, j, k], P[i + 1, j, k], P[i + 1, j + 1, k], P[i, j + 1, k]])
    for j, name in ((0, "y0"), (ny - 1, "y1")):
        if name in skip:
            continue
        for i in range(nx - 1):
            for k in range(nz - 1):
                F.append([P[i, j, k], P[i + 1, j, k], P[i + 1, j, k + 1], P[i, j, k + 1]])
    for i, name in ((0, "x0"), (nx - 1, "x1")):
        if name in skip:
            continue
        for j in range(ny - 1):
            for k in range(nz - 1):
                F.append([P[i, j, k], P[i, j + 1, k], P[i, j + 1, k + 1], P[i, j, k + 1]])
    return np.array(F)


def _shaded(F, color):
    """양면 Lambert 음영. 색은 범주(성분 부류)이므로 명도 변조가 값을 뜻하지 않는다."""
    light = np.array(ATLAS_LIGHT) / np.linalg.norm(ATLAS_LIGHT)
    n = np.cross(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    sh = 0.62 + 0.38 * np.abs(n @ light)
    return np.clip(np.array(to_rgb(color))[None, :] * sh[:, None], 0.0, 1.0)


def _box_edges(L, b, h):
    c = np.array([[x, y, z] for x in (0, L) for y in (0, b) for z in (0, h)])
    return [(c[a], c[q]) for a in range(8) for q in range(a + 1, 8)
            if np.count_nonzero(np.abs(c[a] - c[q]) > 0) == 1]


def _outline_edges(g):
    """변형 전 윤곽. 상자는 열두 모서리, L-브래킷은 L자 둘레, 두 층 구조는 상자에 계면 사각형을 더한다."""
    if g.get("kind") in ("L", "T"):
        L, b, h, a = (float(g[k]) for k in ("L", "b", "h", "a"))
        ring = ([(0.0, 0.0), (L, 0.0), (L, b + a), (L - b, b + a), (L - b, b), (0.0, b)] if g["kind"] == "L" else
                [(0.0, 0.0), (L - b, 0.0), (L - b, -a), (L, -a), (L, b + a), (L - b, b + a), (L - b, b), (0.0, b)])
        E = [((p[0], p[1], z), (q[0], q[1], z)) for z in (0.0, h)
             for p, q in zip(ring, ring[1:] + ring[:1])]
        E += [((x, y, 0.0), (x, y, h)) for x, y in ring]
        return [(np.array(p_), np.array(q_)) for p_, q_ in E]
    E = _box_edges(g["L"], g["b"], g["h"])
    if g.get("kind") == "bilayer":
        z = 0.5 * float(g["h"])
        c = [(0.0, 0.0), (g["L"], 0.0), (g["L"], g["b"]), (0.0, g["b"])]
        E += [(np.array([p[0], p[1], z]), np.array([q[0], q[1], z]))
              for p, q in zip(c, c[1:] + c[:1])]
    return E


def _atlas_rows(data_dir):
    """행마다 (구조 기록, [(블록 격자 크기, 안쪽 면, {모드: (n, 6) 배열})]). 기존 세 구조는 공용 도감,
    상자 밖 두 구조는 구조별 도감에서 읽는다."""
    with open(os.path.join(data_dir, "p5_mode_character.json"), encoding="utf-8") as f:
        atlas = json.load(f)
    grid = tuple(atlas["render_grid"])
    shared = {}
    for r in _read_csv(data_dir, "p5_mode_shapes.csv"):
        shared.setdefault((r["structure"], int(r["mode"])), []).append(
            [float(r[k]) for k in ("x", "y", "z", "ux", "uy", "uz")])
    rows = {}
    for tag, *_ in ATLAS:
        if tag in ATLAS_EXTRA and not os.path.exists(os.path.join(data_dir, f"p5_mode_atlas_{tag}.json")):
            continue                      # 구조별 도감이 아직 없으면 그 행을 건너뛴다(T-브래킷은 참조 뒤에 만든다)
        if tag not in ATLAS_EXTRA:
            rows[tag] = (atlas["structures"][tag],
                         [(grid, frozenset(), {m: np.array(shared[(tag, m)]) for m in range(1, 5)})])
            continue
        with open(os.path.join(data_dir, f"p5_mode_atlas_{tag}.json"), encoding="utf-8") as f:
            s = json.load(f)
        per = {}
        for r in _read_csv(data_dir, f"p5_mode_shapes_{tag}.csv"):
            per.setdefault((int(r["block"]), int(r["mode"])), []).append(
                [float(r[k]) for k in ("x", "y", "z", "ux", "uy", "uz")])
        inner = {"L": L_INNER_FACES, "T": T_INNER_FACES}.get(s["geometry"].get("kind"), (frozenset(),))
        rows[tag] = (s, [(tuple(bk["n"]), frozenset(inner[i]),
                          {m: np.array(per[(i, m)]) for m in range(1, 5)})
                         for i, bk in enumerate(s["render_blocks"])])
    return rows


def _sci(v):
    e = int(np.floor(np.log10(abs(v))))
    return f"{v:.3f}" if e == 0 else f"{v / 10 ** e:.3f}×10$^{{{e}}}$"



def fig_modes3d(data_dir: str = DATA_DIR, outdir: str = FIG_DIR, detector: bool = True) -> str:
    """여섯 구조 × 모드 1–4의 참조 모드형상(r2에서 T-브래킷 추가). 테두리는 성분 공유 규칙이 벽을 예측한 모드.

    `detector=False`는 대각 탐지기 주석(칸마다 "diag. n/20", 저장 스팬의 max|C|, 예측 벽 테두리)을 빼고
    형상·성격·참조 고유값만 남긴 판을 `p5_fig_modes3d_plain.png`로 쓴다. 본문이 대각 규칙을 주장하지 않게 되어
    탐지기 수치는 보충자료(Note S4)로만 간다. 기본값이면 커밋된 그림 그대로다."""
    rows_data = _atlas_rows(data_dir)
    atlas_rows = [row for row in ATLAS if row[0] in rows_data]
    cls_color = {"z": C_ZDOM, "y": C_YDOM, "x": C_XDOM}
    weights = [ATLAS_ROW_HEIGHT.get(t, 1.0) for t, *_ in atlas_rows]
    top_in, bottom_in = 0.31, 0.02
    H = ATLAS_ROW_IN * sum(weights) + top_in + bottom_in
    fy = lambda inch: inch / H
    fig = plt.figure(figsize=(7.48, H))
    ncol = 4
    left, right = 0.118, 0.998
    cw = (right - left) / ncol
    top = 1.0 - fy(top_in)
    y_cursor = top
    used = set()
    for (tag, name, bc, hl, csv_name, span_tag), wgt in zip(atlas_rows, weights):
        s, blocks = rows_data[tag]
        g, faces, modes = s["geometry"], s["faces"], s["modes"]
        dc = _diag_counts(data_dir, csv_name) if detector else None
        sm = _span_medians(data_dir, span_tag) if detector else None
        wall = predicted_wall([m["dominant"] for m in modes[:4]]) if detector else None
        rh = fy(ATLAS_ROW_IN * wgt)
        y0 = y_cursor - rh
        y_cursor = y0
        fig.text(0.006, y0 + rh * 0.60, name, fontsize=8.6, weight="bold", color=INK,
                 va="center")
        fig.text(0.006, y0 + rh * 0.60 - fy(0.156), f"{bc}\n{hl}", fontsize=6.8,
                 color=INK_MUTED, va="top", linespacing=1.3)
        (x0, x1), (y0l, y1l), (z0, z1) = ATLAS_ROW_LIMITS.get(tag, ATLAS_LIMITS)
        for ci in range(ncol):
            m = ci + 1
            mi = modes[ci]
            used.add(mi["dominant"])
            ax = fig.add_axes([left + ci * cw - 0.03, y0 + rh * 0.10, cw + 0.06, rh * 0.72],
                              projection="3d")
            ax.patch.set_alpha(0.0)
            F = []
            amp = max(float(np.abs(sh[m][:, 3:]).max()) for _, _, sh in blocks)
            for n, inner, sh in blocks:
                A = sh[m]
                X = A[:, :3].reshape(*n, 3)
                U = A[:, 3:].reshape(*n, 3)
                F.append(_block_faces(X + U / amp * ATLAS_AMP, inner))
            F = np.concatenate(F)
            ax.add_collection3d(Poly3DCollection(
                F, facecolors=_shaded(F, cls_color[mi["dominant"]]), edgecolors="none",
                linewidths=0))
            if g.get("kind") == "bilayer":
                # 재료 계면(두께 중앙)을 보이는 두 옆면(y = 0, x = L)에 변형된 위치로 긋는다. 면 색 위에서
                # 보이도록 흰 선이고, mplot3d가 깊이로 다시 매기는 면 순서보다 위에 오도록 zorder를 준다.
                for n, _inner, sh in blocks:
                    A = sh[m]
                    Dm = (A[:, :3] + A[:, 3:] / amp * ATLAS_AMP).reshape(*n, 3)
                    for line in (Dm[:, 0, n[2] // 2], Dm[-1, :, n[2] // 2]):
                        ax.plot(*line.T, color="#ffffff", lw=0.7, zorder=20)
            for p_, q_ in _outline_edges(g):
                ax.plot(*zip(p_, q_), color=OUTLINE, lw=0.4, ls=(0, (2, 2)))
            for xf in ([0.0] if faces == "x0" else [0.0, g["L"]]):
                pad = 0.03
                ax.add_collection3d(Poly3DCollection(
                    [np.array([[xf, -pad, -pad], [xf, g["b"] + pad, -pad],
                               [xf, g["b"] + pad, g["h"] + pad], [xf, -pad, g["h"] + pad]])],
                    facecolors=CLAMP, edgecolors=CLAMP_EDGE, linewidths=0.4, alpha=0.9))
            ax.set_xlim(x0, x1); ax.set_ylim(y0l, y1l); ax.set_zlim(z0, z1)
            ax.set_box_aspect((x1 - x0, y1l - y0l, z1 - z0), zoom=ATLAS_ROW_ZOOM.get(tag, 1.42))
            ax.set_proj_type("ortho")
            view = ATLAS_ROW_VIEW.get(tag, ATLAS_VIEW)
            ax.view_init(elev=view[0], azim=view[1])
            ax.set_axis_off()

            x_text = left + ci * cw + 0.008
            onset = m == wall
            fig.text(x_text, y0 + rh - fy(0.096), f"Mode {m}", fontsize=7.4, color=INK,
                     weight="bold", va="top")
            fig.text(x_text, y0 + rh - fy(0.254), f"{mi['character']} ({mi['dominant']})",
                     fontsize=6.6, color=INK_MUTED, va="top")
            if detector:
                fig.text(left + (ci + 1) * cw - 0.008, y0 + rh - fy(0.096),
                         "diag. –" if dc is None else f"diag. {dc[m]}/20",
                         fontsize=7.0, ha="right", va="top", color=INK,
                         weight="bold" if onset else "normal")
            lines = [f"Λ* = {_sci(mi['lam_star'])}"]
            if m >= 3 and sm is not None:
                lines.append(f"stored 1–{m - 1}: max|C| = {sm[m - 1]:.3g}")
            fig.text(x_text, y0 + fy(0.041), "\n".join(lines), fontsize=6.4,
                     color=INK_MUTED, va="bottom", linespacing=1.3)
            if onset:
                fig.patches.append(FancyBboxPatch(
                    (left + ci * cw + 0.002, y0 + fy(0.027)), cw - 0.004, rh - fy(0.053),
                    boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                    fill=False, lw=0.9, ec=INK, zorder=10))
    handles = [Patch(color=C_ZDOM, label="z-dominant (bending, torsion)"),
               Patch(color=C_YDOM, label="y-dominant (lateral)")]
    if "x" in used:
        handles.append(Patch(color=C_XDOM, label="x-dominant (axial)"))
    handles.append(Patch(facecolor=CLAMP, edgecolor=CLAMP_EDGE, label="clamped face"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.112, 1.0), ncol=len(handles),
               fontsize=7.0, frameon=False, handlelength=1.2, columnspacing=1.6)
    return _save(fig, outdir, "p5_fig_modes3d.png" if detector else "p5_fig_modes3d_plain.png")


def fig_modes3d_plain(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """탐지기 주석 없는 참조 모드형상."""
    return fig_modes3d(data_dir, outdir, detector=False)


# ─────────────────────────────────────────────────────────────────────────────
# 그림 — 전이의 시드 수준 관계(E14)
# ─────────────────────────────────────────────────────────────────────────────

TRANSITION_MARKERS = ("o", "s", "^")        # 본실험, E13-a, E13-b — 흑백에서 모양만으로
TRANSITION_NAMES = ("Baseline", "Thick block", "Clamped–clamped block")


def fig_transition(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """(a) 등록된 추정량 — 로지스틱 적합과 시드 군집 부트스트랩 띠, 관측 120점.
    (b) 사후 관찰 — 단계 k = 2의 결과 부류별 시드 비대각. 곡선과 띠는 `p5_stats`가 쓴
    산출물에서 읽는다(렌더러는 적합하지 않는다)."""
    from ..drivers import p5_stats
    with open(os.path.join(data_dir, "p5_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    cur, reg = stats["e14_curve"], stats["e14_registered"]
    obs = p5_stats.e14_observations(data_dir)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.45),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    ax1.fill_between(cur["x"], cur["lo"], cur["hi"], color=BAND, lw=0, zorder=1)
    ax1.plot(cur["x"], cur["fit"], color=INK, lw=1.6, zorder=3)
    for gi, mk in enumerate(TRANSITION_MARKERS):
        sel = obs["structure"] == gi
        yy = np.where(obs["y"][sel] > 0, 1.07, -0.07) + (gi - 1) * 0.025
        ax1.plot(obs["x"][sel], yy, ls="none", marker=mk, ms=4.6, color=INK_MUTED,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=4,
                 label=TRANSITION_NAMES[gi])
    # 추정치는 캡션에 쓴다(형식 규약 §4: 그림 안에는 데이터만).
    ax1.text(0.13, 1.07, "Correct", fontsize=7.4, color=INK_MUTED, va="center")
    ax1.text(0.13, -0.07, "Not\ncorrect", fontsize=7.4, color=INK_MUTED, va="center")
    ax1.set_xlim(-3.35, 0.12); ax1.set_ylim(-0.17, 1.17)
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_xlabel("Stored-span log$_{10}$ max |C$_{ij}$| at stage k", fontsize=9)
    ax1.set_ylabel("P(correct at mode k + 1)", fontsize=9)
    ax1.set_title("(a) Registered estimator", fontsize=9.5, color=INK, pad=7)
    ax1.legend(fontsize=7.8, frameon=False, loc="lower left", handletextpad=0.3)

    k2 = obs["k"] == 2
    cls_mk = {"correct": ("o", INK, INK), "lower_mode_basin": ("x", INK, INK),
              "other": ("o", "white", INK_MUTED)}
    rows = []
    for gi, (tag, _) in enumerate(p5_stats.E14_STRUCTURES):
        out = {(r["mode"], r["seed"]): r["outcome"] for r in p5_stats.load(data_dir, tag)}
        sel = k2 & (obs["structure"] == gi)
        for x, sd in zip(obs["x"][sel], obs["seed"][sel]):
            o = out[(3, int(sd))]
            rows.append((gi, x, o if o in ("correct", "lower_mode_basin") else "other"))
    offs = {"correct": 0.22, "other": 0.0, "lower_mode_basin": -0.22}
    for cls, (mk, fc, ec) in cls_mk.items():
        pts = [(x, 2 - gi + offs[cls]) for gi, x, c in rows if c == cls]
        if pts:
            xs, ys = zip(*pts)
            ax2.plot(xs, ys, ls="none", marker=mk, ms=5.2 if mk == "o" else 5.6,
                     markerfacecolor=fc, markeredgecolor=ec,
                     markeredgewidth=0.9 if mk == "x" else 0.8, color=ec, zorder=3,
                     label={"correct": "Correct", "lower_mode_basin": "Lower-mode basin",
                            "other": "Other failure"}[cls])
    ax2.set_yticks([2, 1, 0]); ax2.set_yticklabels(TRANSITION_NAMES, fontsize=9)
    ax2.set_ylim(-0.5, 2.62)
    ax2.set_xlim(-3.35, 0.12)
    ax2.set_xlabel("Stored-span log$_{10}$ max |C$_{ij}$| at stage k = 2", fontsize=9)
    ax2.set_title("(b) Outcome class at mode 3 (post hoc)", fontsize=9.5, color=INK, pad=7)
    ax2.legend(fontsize=7.6, frameon=False, loc="upper left", ncol=3, handletextpad=0.2,
               columnspacing=0.9, bbox_to_anchor=(0.0, 1.02))
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8.5, colors=INK_MUTED, length=3)
        ax.grid(color="#e6e6e3", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#cfcfca")
    ax2.tick_params(axis="y", length=0, colors=INK)
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_transition.png")


# ─────────────────────────────────────────────────────────────────────────────
# 그림 — L-브래킷 모드 6 단계의 궤적(E21h, 사전규정 2026-10-14 §3.1의 보조 판독)
# ─────────────────────────────────────────────────────────────────────────────

# 세 조건과 그 색·선종류. 색은 검증된 범주형 팔레트의 슬롯 1–3을 고정 순서로 쓴다(세 색 ΔE 9.2 deutan·
# 27.6 normal 통과; 초록은 배경 대비 2.74라 선 끝에 조건 이름을 글자로 단다). 선종류가 같은 구분을 이중으로 싣는다.
STAGE6 = (("e21lb_s6_norm_x4", "Fourfold schedule, normalized", C_DIAG, "-"),
          ("e21lb_s6_raw_x4", "Fourfold schedule, raw", C_EXACT, "--"),
          ("e21lb_s6_norm_w256", "Width 256, normalized", C_QR, ":"),
          # r2(E23): 높은 학습률 구간을 묶은 80,000회 일정과 Fourier 입력(20,000회). 다섯 색 순서는 검증기 통과
          # (CVD 최악 인접 ΔE 9.1, 정상시 19.6). 대비 경고는 선종류와 범례가 보조 부호다.
          ("e21lb_s6_norm_x4lo", "High rate held, normalized", C_FIXED, "-."),
          ("e21lb_s6_norm_ff", "Fourier input, normalized", C_REORTH, (0, (3, 1, 1, 1))),
          # r2(E26a): 원좌표 Fourier 입력(표 6의 (viii)). 슬롯 6을 고정 순서로 더했다 — 여섯 색 검증 통과(CVD 최악 인접
          # ΔE 9.1, 정상시 19.6, 대비 경고는 선종류·범례가 보조 부호).
          ("e21lb_s6_raw_ff", "Fourier input, raw", C_SLOT6, (0, (5, 1, 1, 1, 1, 1))))
STAGE6_EIG_TOL = 0.05            # (c)의 문턱 = (1 + 0.05)·λ6 — 채점 규칙의 고유값 기준(§3.4)
STAGE6_SMOOTH = 40               # (c)는 시드마다 40 스냅숏(1,000회) 후행 중앙값으로 학습 잡음을 누른 뒤 센다
STAGE6_REDUCTIONS = (26_666, 53_332)   # 반복 4배 일정의 StepLR 감소 시점(80,000 // 3의 배수)


def stage6_hist(data_dir: str, tag: str):
    """E21h 단계의 감사 격자 Λ 이력 — (반복, Λ[스냅숏, 시드]). `grid_v2(save_hist=)`가 커밋한 것을 읽기만 한다."""
    z = np.load(os.path.join(data_dir, f"p5_hist_{tag}.npz"))
    lam = np.asarray(z["exact_mc_m6"], dtype=float)
    return np.arange(lam.shape[0]) * int(z["snapshot_every"]), lam


def _trailing_median(lam, window: int):
    """시드마다 직전 `window` 스냅숏(자기 포함)의 중앙값. 처음 몇 스냅숏은 가진 만큼으로."""
    out = np.empty_like(lam)
    for i in range(lam.shape[0]):
        out[i] = np.median(lam[max(0, i - window + 1):i + 1], axis=0)
    return out


def stage6_counts(data_dir: str, tag: str, threshold: float, smooth: int | None = None):
    """반복마다 Λ가 `threshold` 아래인 시드 수. `smooth`를 주면 시드별 후행 중앙값 위에서 센다."""
    its, lam = stage6_hist(data_dir, tag)
    if smooth:
        lam = _trailing_median(lam, smooth)
    return its, (lam < threshold).sum(axis=1)


def _lbracket_reference(data_dir: str, modes=(6, 7, 8)) -> dict:
    return {int(r["mode"]): float(r["lam_star"])
            for r in _read_csv(data_dir, "p5_reference_e21_lbracket.csv") if int(r["mode"]) in modes}


def fig_stage6(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """모드 6 단계의 궤적 — (a)(b) 반복 4배 일정의 시드별 감사 격자 Λ(정규화·원좌표), (c) 문턱 아래 시드 수.

    형태: 연속축(반복) 위의 궤적이라 선도. 시드별 선은 얇게, 중앙값은 굵게 그리고, 참조 고유값 λ6·λ7·λ8은
    점선, 학습률 감소 시점은 파선으로 둔다. 초기 반복의 큰 Λ는 축 밖으로 둔다 — 원고의 논지는 모드 8 근처
    (Λ ≈ 1.6)에서 모드 6(1.288)으로 내려가는 시점이기 때문이다. (c)의 문턱은 채점 규칙의 고유값 기준
    (1.05·λ6)이고, 스냅숏마다의 학습 잡음이 문턱 근처에서 수를 흔들어 시드별 1,000회 후행 중앙값 위에서 센다.
    폭 256 조건은 20,000회 실행이다. 참조선 라벨은 궤적이 지나지 않는 왼쪽 끝(초기 Λ > 1.6)에 둔다.
    r2: (c)에 표 6의 (viii)(원좌표 Fourier, E26a)을 더했다 — (c)는 표 6의 (iii)–(viii)이다."""
    ref = _lbracket_reference(data_dir)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, (tag, label, color, _), title in zip(axes[:2], STAGE6[:2],
                                                ("(a) Normalized coordinates", "(b) Raw coordinates")):
        its, lam = stage6_hist(data_dir, tag)
        for s_ in range(lam.shape[1]):
            ax.plot(its, lam[:, s_], color=color, lw=0.6, alpha=0.45, zorder=2)
        ax.plot(its, np.median(lam, axis=1), color=color, lw=1.9, zorder=3)
        for m, lv in ref.items():
            ax.axhline(lv, color=INK_MUTED, lw=1.0, ls=":", zorder=1)
            ax.text(1_500, lv - 0.004, f"Mode {m}", fontsize=7.5, color=INK_MUTED, ha="left", va="top")
        ax.set_ylim(1.25, 1.70)
        ax.set_title(title, fontsize=9.5, color=INK, pad=7)
    axes[0].set_ylabel("Audit-grid Λ", fontsize=9)
    axes[1].set_yticklabels([])

    ax = axes[2]
    thr = (1 + STAGE6_EIG_TOL) * ref[6]
    for tag, label, color, ls in STAGE6:
        if not os.path.exists(os.path.join(data_dir, f"p5_hist_{tag}.npz")):
            continue                # E23 이력이 생기기 전에는 세 조건만 그린다
        its, n = stage6_counts(data_dir, tag, thr, smooth=STAGE6_SMOOTH)
        ax.plot(its, n, color=color, ls=ls, lw=1.8, label=label, zorder=3)
    ax.set_ylim(-0.5, 21)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel(r"Seeds within 5% of $\lambda_6$", fontsize=9)
    ax.set_title("(c) Seeds that reached mode 6", fontsize=9.5, color=INK, pad=7)
    short = {"Fourfold schedule, normalized": "Fourfold, normalized", "Fourfold schedule, raw": "Fourfold, raw",
             "High rate held, normalized": "High rate held", "Fourier input, normalized": "Fourier, normalized",
             "Width 256, normalized": "Width 256", "Fourier input, raw": "Fourier, raw"}
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, [short.get(t, t) for t in labels], fontsize=7.3, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.6)

    for ax in axes:
        for x in STAGE6_REDUCTIONS:
            ax.axvline(x, color="#9a9892", lw=1.0, ls="--", zorder=1)
        ax.set_xlim(0, 80_000)
        ax.set_xticks([0, 20_000, 40_000, 60_000, 80_000])
        ax.set_xticklabels(["0", "20,000", "40,000", "60,000", "80,000"])
        ax.set_xlabel("Iteration", fontsize=9)
        ax.tick_params(labelsize=8.5, colors=INK_MUTED, length=3)
        ax.grid(color="#e6e6e3", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#cfcfca")
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_stage6.png")


# ── 개념도(r2): 해석기의 흐름과 세 층, 검증 프로토콜 흐름도 ──────────────────────────
# 자료를 읽지 않는 도식이다. 층 색은 검증된 범주형 팔레트의 슬롯을 고정 순서로 쓰고(계기 = 슬롯 1, 대수 = 슬롯 2,
# 최적화 = 슬롯 3, 표현 = 회색), 색만으로 구별하지 않도록 층마다 이름을 글자로 단다.
LAYER_COLORS = {"instrument": C_DIAG, "algebra": C_EXACT, "optimization": C_QR, "representation": "#8a8984"}


def _tint(hex_color: str, t: float = 0.86):
    r, g, b = to_rgb(hex_color)
    return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)


def _box(ax, x, y, w, h, text, edge, face="white", size=8.2, weight="normal", style="round,pad=0.012,rounding_size=0.018"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, linewidth=1.1, edgecolor=edge, facecolor=face,
                                zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight,
            zorder=4, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, color=INK_MUTED, style="-|>", lw=1.1, rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=5,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


def fig_pipeline(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """그림 1(r2) — 순차 신경 고유해석의 흐름(왼쪽)과 세 층·전제 조건(오른쪽). `data_dir`는 쓰지 않는다(도식)."""
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # (a) 흐름 — 학습 경로는 세로, 측정 경로는 오른쪽 가지
    ax.text(0.0, 0.985, "(a) Sequential solver, stage k", fontsize=9.5, color=INK, weight="bold", va="top")
    X, W = 0.03, 0.25
    _box(ax, X, 0.77, W, 0.10, "Training quadrature\n(Gauss family or Monte Carlo)", C_DIAG, size=7.8)
    _box(ax, X, 0.56, W, 0.12, "Stage network u = d(x) N(x)\nminimizes the Rayleigh quotient\nor the strong-form residual",
         C_QR, size=7.8)
    _box(ax, X, 0.36, W, 0.10, "Output stored as a column of Φ\n(raw, or orthogonalized)", C_EXACT, size=7.8)
    # r6.1: 대각 규칙은 저장 관행의 뺄셈(식 (3))으로만 남고 QR은 정확 사영의 한 계산법이라 상자에서 뺐다.
    _box(ax, X, 0.14, W, 0.12, "Deflation for stage k + 1\n(exact projection, diagonal\nsubtraction, or penalty)",
         C_EXACT, size=7.8)
    _arrow(ax, X + W / 2, 0.77, X + W / 2, 0.68)
    _arrow(ax, X + W / 2, 0.56, X + W / 2, 0.46)
    _arrow(ax, X + W / 2, 0.36, X + W / 2, 0.26)
    ax.annotate("", xy=(X, 0.62), xytext=(X, 0.21), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.1, connectionstyle="arc3,rad=-0.55"))
    ax.text(X - 0.026, 0.415, "next\nstage", fontsize=7.2, color=INK_MUTED, ha="center", va="center", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    M = 0.32
    _box(ax, M, 0.585, 0.135, 0.07, "Audit grid,\nnever trained on", C_DIAG, size=7.4)
    _box(ax, M, 0.43, 0.135, 0.07, "Quadrature ladder,\nfour orders", C_DIAG, size=7.4)
    _arrow(ax, X + W, 0.62, M, 0.62)
    _arrow(ax, M + 0.0675, 0.585, M + 0.0675, 0.50)
    ax.text(M + 0.0675, 0.405, "every reported Λ,\nshape, MAC, history,\nGram matrix", fontsize=6.9,
            color=INK_MUTED, ha="center", va="top")
    # (b) 층 — 아래에서 위로 진단한다
    ax.text(0.515, 0.985, "(b) Layers of a higher-mode failure", fontsize=9.5, color=INK, weight="bold", va="top")
    rows = [("optimization", "Optimization", "Does the stage reach the mode?",
             "stage schedule, input embedding, coordinate scaling"),
            ("algebra", "Algebra", "Is the stored span removed?",
             "orthogonality drift max|C|, exact projection in the quadrature of use"),
            ("instrument", "Instrument", "Is the trained network measurable?",
             "audit grid, ladder, gate, audit/training ratio"),
            ("representation", "Representation and formulation (preconditions)",
             "Can the trial space hold the mode, and does the objective select it?",
             "representability probe; objective and boundary treatment")]
    BX, BW, BH, y = 0.545, 0.445, 0.17, 0.765
    for key, name, q, tools in rows:
        c = LAYER_COLORS[key]
        ax.add_patch(FancyBboxPatch((BX, y), BW, BH, boxstyle="round,pad=0.008,rounding_size=0.014",
                                    linewidth=1.2, edgecolor=c, facecolor=_tint(c), zorder=3))
        ax.text(BX + 0.014, y + BH - 0.045, name, fontsize=8.6, weight="bold", color=INK, zorder=4)
        ax.text(BX + 0.014, y + BH - 0.095, q, fontsize=7.7 if len(q) < 50 else 7.0, color=INK, zorder=4)
        ax.text(BX + 0.014, y + 0.025, tools, fontsize=7.0, color=INK_MUTED, zorder=4, style="italic")
        y -= 0.205
    ax.annotate("", xy=(0.525, 0.905), xytext=(0.525, 0.18), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.0))
    ax.text(0.512, 0.54, "diagnosed from the bottom up", rotation=90, fontsize=7.0, color=INK_MUTED,
            va="center", ha="center")
    return _save(fig, outdir, "p5_fig_pipeline.png")


def fig_protocol(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """그림 3(r2) — a posteriori 검증 프로토콜의 흐름도. 검사는 계기 층부터 위로 읽고, 실패한 검사는 그 층의 처방을
    가리킨다. 최적화 층은 참조 없는 재풀이 검사다: 저장 모드에서 다른 경로(Fourier 입력, 긴 일정, 정규화 좌표)로 다시
    풀어 감사 Λ가 가장 낮은 해를 지키고, 감소가 허용오차를 넘으면 첫 풀이가 준최적이었다는 증거다(한쪽 방향, 원고
    명제 2 — 건너뜀과 덜 수렴한 혼합은 가르지 못한다). 표현 가능성 탐침도 한쪽 방향이라 낮은 함수를 찾지 못하면 판정 보류다.
    끝 상자는 "더 개선을 찾지 못했다"이지 정확성 인증이 아니다(종합 검토 2026-10-23). r4.1(검토 2026-10-30 §13.3–13.5):
    울림은 "더 낮은 허용 값을 찾았다"로 쓰고 오차 하한은 명제 2의 조건부 해석으로 두며, 하한 게이트는 하한이 있을 때만,
    안정한 해가 없는 단계 위에서 푼 단계도 판정 보류다. `data_dir`는 쓰지 않는다."""
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    dec = "round4,pad=0.012"
    CX, CW = 0.03, 0.54
    mid = CX + CW / 2
    RX, RW = 0.69, 0.29
    _box(ax, CX + 0.08, 0.88, CW - 0.16, 0.07, "Train stage k on its training quadrature", INK_MUTED, size=8.2)
    checks = [("instrument", 0.70, "Instrument: audit grid, ladder spread s ≤ 10⁻³,\nlower bound if available, "
               "audit/training ratio near 1?"),
              ("algebra", 0.52, "Algebra: Gram matrix recorded (cond G, drift max|C|);\nsubtraction exact in "
               "the quadrature of use?"),
              ("optimization", 0.34, "Optimization: do re-solves along other paths (Fourier\ninput, longer schedule, "
               "normalized coordinates) stay above (1 − t)Λ?")]
    for key, y, text in checks:
        c = LAYER_COLORS[key]
        _box(ax, CX, y, CW, 0.11, text, c, face=_tint(c), style=dec, size=7.8)
    _box(ax, CX + 0.04, 0.03, CW - 0.08, 0.12, "Report the mode; continue with stage k + 1\n"
         "(no further improvement found —\nnot a certificate of accuracy)", INK_MUTED,
         face="#f4f4f1", weight="bold", size=7.4)
    # 세로 흐름(통과 = yes)
    for y0, y1, lab in ((0.88, 0.81, ""), (0.70, 0.63, "yes"), (0.52, 0.45, "yes"), (0.34, 0.155, "yes")):
        _arrow(ax, mid, y0, mid, y1)
        if lab:
            ax.text(mid + 0.012, (y0 + y1) / 2, lab, fontsize=7.4, color=INK_MUTED, va="center")
    # 처방(오른쪽)
    _box(ax, RX, 0.70, RW, 0.11, "Redraw every iteration, node-free\nsampling; re-solve the stage;\n"
         "no stable solution: undetermined,\nas are the stages solved from it", LAYER_COLORS["instrument"], size=7.0)
    _box(ax, RX, 0.53, RW, 0.09, "Exact projection or re-orthogonalize\nat use; re-solve the stage",
         LAYER_COLORS["algebra"], size=7.4)
    _box(ax, RX, 0.345, RW, 0.11, "Keep the lowest Λ: a lower admissible\nvalue was found; flag and re-test\n"
         "(error bound conditional on\nProposition 2)", LAYER_COLORS["optimization"], size=7.0)
    rep = LAYER_COLORS["representation"]
    _box(ax, RX, 0.13, RW, 0.12, "Benchmark problems only — probe:\nfitted target deflated below the stage?\n"
         "yes: optimization path; no: undetermined", rep, face=_tint(rep), style=dec, size=7.0)
    for y, lab in ((0.755, "no"), (0.575, "no"), (0.415, "no: Λ lower\nby > t")):
        _arrow(ax, CX + CW, y, RX, y)
        ax.text((CX + CW + RX) / 2, y + 0.012, lab, fontsize=6.9 if "\n" in lab else 7.4, color=INK_MUTED,
                ha="center", va="bottom")
    _arrow(ax, RX, 0.37, CX + CW, 0.37)
    ax.text((CX + CW + RX) / 2, 0.358, "re-test", fontsize=6.9, color=INK_MUTED, ha="center", va="top")
    # 목표 형상이 있을 때만 — 점선 화살표
    ax.annotate("", xy=(RX + RW / 2, 0.25), xytext=(RX + RW / 2, 0.345),
                arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.0, ls=(0, (3, 2)), shrinkA=0, shrinkB=0))
    ax.text(RX + RW / 2 + 0.012, 0.30, "target shape\navailable", fontsize=6.6, color=INK_MUTED, va="center")
    return _save(fig, outdir, "p5_fig_protocol.png")


# ── 그림 7(r2): 강형식 arm(E24) ───────────────────────────────────────────────────────────────
# 형태: (a)(b) 단계 → 참조 모드 지도 — 단계 k(가로)에서 시드가 짝지어진 참조 모드(세로; MAC < 0.9는 맨 아래 줄)를 거품
# 넓이로 센다. 점선 대각선이 순서대로 찾는 경우다(변분형의 Rayleigh 몫 최소화가 정하는 순서). (c) 셀마다 감사 Rayleigh 몫과
# 학습된 λ의 차이 대 자유면 견인력의 일(질량당, Green 항등식 분해 `p5_exploit.e24_green`) — 점선 y = x 위에 놓이면 차이를
# 표면 일이 다 설명한다. 색은 검증된 팔레트 슬롯 1(파랑) = 상자 조건, 슬롯 2(주황) = L-브래킷, 마커 모양이 같은 정보를 싣는다.
E24_FIG = {"box": ("e24_pinn_box", "(i) Baseline"), "thick": ("e24_pinn_thick", "(ii) Thick block"),
           "lbracket": ("e24_pinn_lb", "(vi) L-bracket")}
E24_FIG_MODES = 6


def _accurate(r) -> bool:
    import math
    return (r["outcome"] != "invalid_quadrature" and r["matched_mode"] == r["mode"] and r["mac"] >= 0.9
            and math.isfinite(r["e_lam"]) and r["e_lam"] <= 0.05)


def stage_mode_counts(records, n_modes: int = E24_FIG_MODES) -> dict:
    """{(단계, 짝 모드): 시드 수} — 짝 모드는 MAC ≥ 0.9일 때만 세고, 그 밖은 0(알아볼 수 없음)으로 센다."""
    out = {}
    for r in records:
        k = int(r["mode"])
        if k > n_modes:
            continue
        m = int(r["matched_mode"]) if r["mac"] >= 0.9 else 0
        out[(k, m)] = out.get((k, m), 0) + 1
    return out


def fig_strong(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """그림 7(r2) — (a)(b) 강형식 단계가 간 참조 모드(시드 수), (c) 감사 Λ − 학습된 λ 대 자유면 견인력의 일.
    상자 조건은 두꺼운 상자 기록이 있으면 그것을 쓴다(규칙 P). Green 분해 산출물이 없는 구조는 (c)에서 빠진다."""
    box = "thick" if os.path.exists(os.path.join(data_dir, f"p5_neural_{E24_FIG['thick'][0]}_records.jsonl")) else "box"
    keys = (box, "lbracket")
    colors, markers = (C_DIAG, C_EXACT), ("o", "^")
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.12]})
    stages = np.arange(1, E24_FIG_MODES + 1)
    for i, (ax, key) in enumerate(zip(axes[:2], keys)):
        tag, title = E24_FIG[key]
        cnt = stage_mode_counts(_jsonl(data_dir, f"p5_neural_{tag}_records.jsonl"))
        ax.plot([0.5, E24_FIG_MODES + 0.5], [0.5, E24_FIG_MODES + 0.5], ls=":", color=INK_MUTED, lw=1.0, zorder=1)
        for (k, m), c in sorted(cnt.items()):
            ax.scatter(k, m, s=22 * c, color=colors[i], alpha=0.9, edgecolor="white", linewidth=0.8, zorder=3)
            if c >= 4:
                ax.text(k, m, str(c), ha="center", va="center", fontsize=6.6, color="white", zorder=4)
        ax.set_xticks(stages); ax.set_yticks(range(0, E24_FIG_MODES + 1))
        ax.set_yticklabels(["MAC < 0.9"] + [str(m) for m in stages], fontsize=8)
        ax.set_xlim(0.4, E24_FIG_MODES + 0.6); ax.set_ylim(-0.6, E24_FIG_MODES + 0.6)
        ax.set_xlabel("Stage", fontsize=9)
        ax.set_ylabel("Matched reference mode" if i == 0 else "", fontsize=9)
        ax.set_title(f"({'ab'[i]}) {title}, strong form", fontsize=9.5, color=INK, pad=6)
    ax = axes[2]
    lim = 0.0
    for key, color, marker in zip(keys, colors, markers):
        tag, title = E24_FIG[key]
        p = os.path.join(data_dir, f"p5_exploit_green_{tag}.csv")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        gap = np.array([float(r["Lam_grid"]) - float(r["lam_param"]) for r in rows])
        sw = np.array([float(r["surface_work"]) for r in rows])
        lim = max(lim, float(np.abs(np.concatenate([gap, sw])).max()))
        ax.scatter(sw, gap, s=16, color=color, marker=marker, alpha=0.85, edgecolor="white", linewidth=0.4,
                   zorder=3, label=title.split(") ")[1])
    lim = 1.5 * (lim or 1.0)
    line = np.concatenate([-np.logspace(np.log10(lim), -3, 200), np.logspace(-3, np.log10(lim), 200)])
    ax.plot(line, line, ls=":", color=INK_MUTED, lw=1.0, zorder=1)
    # 차이는 상자에서 ±3, L-브래킷에서 ±50까지 퍼진다 — 0 근처는 선형(±0.1), 그 밖은 로그인 대칭 로그 축.
    for setter in (ax.set_xscale, ax.set_yscale):
        setter("symlog", linthresh=0.1, linscale=0.6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Free-surface traction work per unit mass", fontsize=9)
    ax.set_ylabel("Audit quotient − trainable eigenvalue", fontsize=9)
    ax.set_title("(c) Green identity, strong form", fontsize=9.5, color=INK, pad=6)
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    for a in axes:
        a.tick_params(labelsize=8.5, colors=INK_MUTED, length=3)
        a.grid(color="#e6e6e3", lw=0.8, zorder=0); a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_strong.png")


# ─────────────────────────────────────────────────────────────────────────────
# 그림 5(r6.3) — 대수 층: 드리프트 법칙, 남은 질량, 학습이 최소화한 몫
# ─────────────────────────────────────────────────────────────────────────────
# 원고 표 3의 일곱 조건: (구조, B, 저장 관행 태그, 정확 사영 태그). B 4,536은 저장 관행만 돌았다.
ALGEBRA_RUNS = (("Baseline", 1134, "e15r", "e15b"), ("Baseline", 283, "e32_b283_orth_mc", "e32_b283_exact_mc"),
                ("Baseline", 4536, "e20r_b4", None), ("T-bracket", 1651, "e32_tb_orth_mc", "e26_tb_raw_mc"))
ALGEBRA_MASS_LINE = 0.01
ALGEBRA_MARKERS = {4: "o", 5: "s", 6: "^"}
# (b)(r6.4, 검토 v2 §1.3): 실행마다 색 — 기준 구조는 표본 크기 순으로 한 색상의 밝음 → 어둠, T-브래킷은 다른 색상의 마름모.
ALGEBRA_RUN_STYLE = (("e32_b283_orth_mc", "Baseline, B = 283", "#86b6ef", "o"), ("e15r", "Baseline, B = 1,134", C_DIAG, "o"),
                     ("e20r_b4", "Baseline, B = 4,536", "#104281", "o"), ("e32_tb_orth_mc", "T-bracket, B = 1,651", C_QR, "D"))
ALGEBRA_ZETA_FLOOR = 1e-6         # 이보다 작은 잔차 질량은 왼쪽 끝에 그린다
ALGEBRA_BAND_ZETA = 0.05          # 띠의 c 범위를 읽는 셀: ζ > 0.05


def algebra_band(mech) -> tuple:
    """(c_lo, c_hi) — 저장 관행 모드 4–6 중 ζ > `ALGEBRA_BAND_ZETA`인 셀의 c = (1 − 비)(1 + ζ)/ζ 범위. 학습 몫이 정확히
    뺀 출력과 잔차의 몫의 질량 가중 평균이면 비 = 1 − cζ/(1 + ζ)이고 c = 1 − (잔차의 몫)/(정확히 뺀 출력의 몫)이다."""
    c = [(1.0 - float(r["ratio_mean"])) * (1.0 + float(r["leak_mean"])) / float(r["leak_mean"]) for r in mech
         if int(r["stage"]) >= 4 and float(r["leak_mean"]) > ALGEBRA_BAND_ZETA]
    return min(c), max(c)


def _acc(r) -> bool:
    """게이트 없는 정확(`p5_stats.accurate`와 같은 규칙)."""
    e = r["e_lam"]
    return (r["outcome"] != "invalid_quadrature" and r["matched_mode"] == r["mode"] and r["mac"] >= 0.9
            and e == e and e <= 0.05)


def fig_algebra(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """대수 층 — (a) 저장 관행에서 저장 함수의 훈련 표본 직교성 드리프트(시드 중앙)와 B, 기울기 −1/2 기준선; (b) 저장 관행
    단계 출력이 훈련 표본에서 내는 몫 — 대각 뺄셈(학습이 최소화한 몫)을 같은 표본의 정확 사영으로 나눈 값(새 표본 평균,
    `p5_exploit.e32_mechanism`)과 잔차 질량 ζ, 실행마다 색(r6.4: 남은 질량 대신 ζ — 표본 크기별 띠가 한 곡선족으로 모인다)과
    질량 가중 평균꼴 1 − cζ/(1 + ζ)의 띠; (c) 단계 출력의 남은 질량(셀마다, 감사 격자)과 정확 여부, 저장 관행 대 정확
    사영. 찬 표식은 정확, 빈 표식은 부정확. (a)·(c)의 색은 규칙(저장 관행 파랑, 정확 사영 주황)이고 모양이 모드다."""
    from matplotlib.ticker import NullFormatter
    recs = {t: _jsonl(data_dir, f"p5_neural_{t}_records.jsonl") for _, _, ts, te in ALGEBRA_RUNS for t in (ts, te) if t}
    mech_path = os.path.join(data_dir, "p5_exploit_e32_mechanism.csv")
    mech = _read_csv(data_dir, "p5_exploit_e32_mechanism.csv") if os.path.exists(mech_path) else None
    fig = plt.figure(figsize=(9.6, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.08], width_ratios=[1, 1.15])
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    ax = ax_a
    base = [(B, ts) for g, B, ts, _ in ALGEBRA_RUNS if g == "Baseline"]
    lo4 = None
    for m, mk in ALGEBRA_MARKERS.items():
        pts = sorted((B, float(np.median([r["batch_offdiag"] for r in recs[ts] if r["mode"] == m]))) for B, ts in base)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C_DIAG, lw=1.4, marker=mk, ms=6,
                markeredgecolor="white", markeredgewidth=0.7, zorder=3)
        ax.text(pts[-1][0] * 1.12, pts[-1][1], f"mode {m}", fontsize=7.6, color=INK_MUTED, ha="left", va="center")
        tb = float(np.median([r["batch_offdiag"] for r in recs["e32_tb_orth_mc"] if r["mode"] == m]))
        ax.scatter([1651], [tb], marker=mk, s=34, facecolor="white", edgecolor=C_DIAG, linewidth=1.1, zorder=4)
        lo4 = pts[0][1] if m == 4 else lo4
    ref_B = np.array([283, 4536], dtype=float)
    ref = lo4 * 0.62 * np.sqrt(283 / ref_B)
    ax.plot(ref_B, ref, color=INK_MUTED, lw=1.0, ls="--", zorder=2)
    ax.text(600, lo4 * 0.62 * np.sqrt(283 / 600) * 1.12, "slope −1/2", fontsize=7.6, color=INK_MUTED, ha="left",
            va="bottom")
    ax.scatter([], [], marker="o", s=30, facecolor="white", edgecolor=C_DIAG, label="T-bracket, B = 1,651")
    ax.legend(fontsize=7.6, frameon=False, loc="upper right", handletextpad=0.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([283, 1134, 4536]); ax.set_xticklabels(["283", "1,134", "4,536"])
    ax.set_yticks([0.01, 0.02, 0.05, 0.1]); ax.set_yticklabels(["0.01", "0.02", "0.05", "0.1"])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(200, 9000); ax.set_ylim(0.008, 0.16)
    ax.set_xlabel("Training sample size B", fontsize=9)
    ax.set_ylabel("Drift max|C|, seed median", fontsize=9)
    ax.set_title("(a) Drift of the stored functions, baseline", fontsize=9.5, color=INK, pad=7)

    ax = ax_b
    if mech is not None:
        c_lo, c_hi = algebra_band(mech)
        zz = np.logspace(np.log10(ALGEBRA_ZETA_FLOOR), np.log10(200.0), 400)
        ax.fill_between(zz, 1.0 - c_hi * zz / (1.0 + zz), 1.0 - c_lo * zz / (1.0 + zz), color=INK_MUTED, alpha=0.12,
                        linewidth=0, zorder=1)
        ax.text(2e-3, 0.42, f"1 − c$_{{\\rm res}}$ζ/(1 + ζ),\nc$_{{\\rm res}}$ = {c_lo:.2f} to {c_hi:.2f}", fontsize=7.6,
                color=INK_MUTED, ha="left",
                va="center", linespacing=1.3)
        for src, label, color, mk in ALGEBRA_RUN_STYLE:
            rs = [r for r in mech if r["source"] == src and int(r["stage"]) >= 4]
            x = np.array([max(float(r["leak_mean"]), ALGEBRA_ZETA_FLOOR) for r in rs])
            y = np.array([float(r["ratio_mean"]) for r in rs])
            a = np.array([r["accurate"] == "True" for r in rs])
            s = 18 if mk == "o" else 15
            ax.scatter(x[a], y[a], s=s, marker=mk, color=color, edgecolor="white", linewidth=0.3, alpha=0.95, zorder=3)
            ax.scatter(x[~a], y[~a], s=s, marker=mk, facecolor="white", edgecolor=color, linewidth=0.9, zorder=3)
            ax.scatter([], [], s=s, marker=mk, color=color, label=label)
        ax.axhline(1.0, color="#cfcfca", lw=0.9, zorder=1)
        ax.axvline(1.0, color=INK_MUTED, lw=0.9, ls=":", zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(ALGEBRA_ZETA_FLOOR * 0.6, 200.0)
        ax.set_xticks([1e-6, 1e-4, 1e-2, 1.0, 1e2])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=7.4, frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.2)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("Residual mass ζ, relative to the exactly subtracted output", fontsize=9)
    ax.set_ylabel("Training quotient, Eq. (3) / Eq. (2)", fontsize=9)
    ax.set_title("(b) The quotient that training minimized", fontsize=9.5, color=INK, pad=7)

    ax = ax_c
    rng = np.random.default_rng(5)
    xt, xl, x0 = [], [], 0.0
    for g, B, ts, te in ALGEBRA_RUNS:
        for m in (4, 5, 6):
            for tag, color, dx in ((te, C_EXACT, -0.17), (ts, C_DIAG, 0.17)):
                if tag is None:
                    continue
                rs = [r for r in recs[tag] if r["mode"] == m]
                y = np.array([max(float(r["projected_mass_fraction"]), 1e-5) for r in rs])
                a = np.array([_acc(r) for r in rs])
                xx = x0 + dx + rng.uniform(-0.09, 0.09, size=len(rs))
                ax.scatter(xx[a], y[a], s=13, marker=ALGEBRA_MARKERS[m], color=color, edgecolor="white", linewidth=0.3,
                           alpha=0.9, zorder=3)
                ax.scatter(xx[~a], y[~a], s=13, marker=ALGEBRA_MARKERS[m], facecolor="white", edgecolor=color,
                           linewidth=0.8, zorder=3)
            xt.append(x0); xl.append(str(m))
            x0 += 1.0
        ax.text(x0 - 2.0, 2.2, f"{g}, B = {B:,}", fontsize=7.8, color=INK, ha="center", va="bottom")
        x0 += 0.6
    ax.axhline(ALGEBRA_MASS_LINE, color=INK_MUTED, lw=0.9, ls=":", zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(1e-4 * 0.8, 6.0)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=8)
    ax.set_xlim(-0.6, x0 - 0.9)
    ax.set_xlabel("Mode of the stage", fontsize=9)
    ax.set_ylabel("Remaining mass", fontsize=9)
    ax.set_title("(c) Remaining mass of the stage output, cell by cell", fontsize=9.5, color=INK, pad=7)
    handles = [plt.Line2D([], [], ls="none", marker="o", color=C_DIAG, ms=5, label="Storage practice, Eq. (3)"),
               plt.Line2D([], [], ls="none", marker="o", color=C_EXACT, ms=5, label="Exact projection, Eq. (2)"),
               plt.Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=INK_MUTED, ms=5,
                          label="Hollow: inaccurate")]
    ax.legend(handles=handles, fontsize=7.6, frameon=False, loc="lower center", ncol=3, handletextpad=0.2,
              bbox_to_anchor=(0.5, -0.36))
    for a in (ax_a, ax_b, ax_c):
        a.tick_params(labelsize=8.2, colors=INK_MUTED, length=3)
        a.grid(color="#e6e6e3", lw=0.8, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            a.spines[side].set_color("#cfcfca")
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_algebra.png")


# ─────────────────────────────────────────────────────────────────────────────
# 그림 6(r6.3) — 순서 검사가 읽는 하강: 검출과 인증의 문턱, 그리고 사각지대
# ─────────────────────────────────────────────────────────────────────────────
ORDER_T, ORDER_T_CERT = 0.05, 0.0528     # 등록 문턱; δ² ≤ 10⁻³에서 감사 고유값의 e_λ = 0.05를 인증하는 t_req(원고 식 (9), r6.5)
ORDER_ZOOM = (-0.10, 0.08)
ORDER_FULL = (-0.45, 0.75)


def _order_rows(data_dir):
    """(행 이름, 하강 배열, 색, 마커, 속 채움) — 첫 통과 여덟 구조(960셀)와 보류 L-브래킷 단계 6."""
    rows = _read_csv(data_dir, "p5_posthoc_order_drops.csv")
    fp = [r for r in rows if r["group"] == "first_pass" and r["drop"] != ""]
    lb = [r for r in rows if r["group"] == "staged_allocation" and r["ladder"] == "lb04 round 1"
          and r["stage"] == "6" and r["drop"] != ""]
    pick = (lambda rs: np.array([float(r["drop"]) for r in rs]))
    acc = [r for r in fp if r["class"] == "accurate"]
    return [("Accurate, distinct eigenvalue", pick([r for r in acc if r["same_cluster"] != "True"]), C_DIAG, "o", True),
            ("Accurate, exactly degenerate pair", pick([r for r in acc if r["same_cluster"] == "True"]), C_DIAG, "o",
             False),
            ("Settled at a higher mode", pick([r for r in fp if r["class"] == "higher"]), C_EXACT, "^", True),
            ("Lower mode or mixture", pick([r for r in fp if r["class"] in ("lower", "other")]), INK_MUTED, "s", True),
            ("Held-out L-bracket, stage 6", pick(lb), C_FIXED, "D", True)]


def fig_order_check(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """순서 검사가 문턱과 견주는 양 — 단계마다 뒤의 사다리 안정 단계 가운데 가장 깊은 하강 1 − Λ_later/Λ_stage
    (`p5_posthoc.order_drops`). (a) 전 구간: 더 높은 모드에 선 단계만 오른쪽에 있다. (b) 0 근처 확대: 정확한 단계는
    정확히 퇴화한 쌍 안에서만 0을 넘고(0.8 % 이하), 보류 L-브래킷의 단계 6은 등록 문턱 아래에 남는다. 행과 마커가 부류를
    싣고 색은 보조다(흑백 인쇄). 축 밖으로 나간 점은 행 위에 개수로 적는다."""
    groups = _order_rows(data_dir)
    rng = np.random.default_rng(7)
    n = len(groups)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v) > 1e-12 else "0")
    for ax, (lo, hi) in zip(axes, (ORDER_FULL, ORDER_ZOOM)):
        if ax is axes[1]:
            ax.axvspan(0.0, ORDER_T, color=BAND, alpha=0.55, lw=0, zorder=0)
        for i, (name, x, color, marker, filled) in enumerate(groups):
            y = n - 1 - i
            inside = (x >= lo) & (x <= hi)
            yy = y + rng.uniform(-0.22, 0.22, size=int(inside.sum()))
            ax.scatter(x[inside], yy, s=16, marker=marker, color=color if filled else "white",
                       edgecolor=color if not filled else "white", linewidth=0.9 if not filled else 0.4,
                       alpha=0.85, zorder=3)
            n_left, n_right = int((x < lo).sum()), int((x > hi).sum())
            if n_left:
                ax.text(lo + 0.004 * (hi - lo), y + 0.38, f"◂ {n_left} further left", fontsize=6.8, color=INK_MUTED,
                        ha="left", va="center")
            if n_right:
                ax.text(hi - 0.004 * (hi - lo), y, f"{n_right} ▸", fontsize=6.8, color=INK_MUTED, ha="right",
                        va="center")
        ax.axvline(0.0, color="#cfcfca", lw=0.9, zorder=1)
        ax.axvline(ORDER_T, color=INK, lw=1.2, zorder=2)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(pct)
        ax.set_xlabel("Deepest drop 1 − Λ$_{later}$ / Λ$_{stage}$", fontsize=9)
    ax = axes[1]
    ax.axvline(0.01, color=INK_MUTED, lw=1.0, ls=":", zorder=2)
    ax.axvline(ORDER_T_CERT, color=INK, lw=1.0, ls="--", zorder=2)
    top = n - 0.02
    ax.text(0.01 - 0.0012, n - 1.4, "0.01", fontsize=7.2, color=INK_MUTED, ha="right", va="center")
    ax.text(ORDER_T - 0.0015, top, "t = 0.05", fontsize=7.2, color=INK, ha="right", va="top")
    ax.text(ORDER_T_CERT + 0.0015, top, "certifies\ne$_λ$ > 0.05", fontsize=7.2, color=INK, ha="left", va="top")
    ax.text(0.03, -0.72, "below t:\nnot flagged", fontsize=7.0, color=INK_MUTED, ha="center", va="center")
    axes[0].text(ORDER_T + 0.012, top, "t = 0.05", fontsize=7.2, color=INK, ha="left", va="top")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([f"{g[0]} ({len(g[1])})" for g in groups][::-1], fontsize=8.2)
    axes[0].set_ylim(-1.0, n + 0.05)
    axes[0].set_title("(a) Every reported stage of the first passes", fontsize=9.5, color=INK, pad=7)
    axes[1].set_title("(b) Near zero: detection and certification", fontsize=9.5, color=INK, pad=7)
    for a in axes:
        a.tick_params(labelsize=8.2, colors=INK_MUTED, length=3)
        a.grid(axis="x", color="#e6e6e3", lw=0.8, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            a.spines[side].set_color("#cfcfca")
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_order_check.png")


# ─────────────────────────────────────────────────────────────────────────────
# 그림 7(r6.3) — 학습 없는 판독: 계산된 그대로 → 정렬 → Rayleigh–Ritz, 실행마다의 비용
# ─────────────────────────────────────────────────────────────────────────────
# 원고 표 5(r6.2)를 옮긴 것이다. 각 수의 출처는 보충자료 출처 목록에 있고, 첫 통과와 원 설정의 합계는 시험이
# `p5_posthoc.json`(order_check)과 맞춘다. (그룹, 실행, 셀 수, 계산된 그대로, 정렬, RR, 비용 문자열)
READOUTS = (
    ("Eight structures", "Original setting", 960, 539, 542, None, "—"),
    ("Eight structures", "First pass", 960, 859, 932, 934, "1"),
    ("(iii) Clamped–clamped block", "First pass", 120, 79, 116, 118, "1"),
    ("(iii) Clamped–clamped block", "End-to-end protocol, four paths", 120, 120, 120, 120, "7.45"),
    ("(iii) Clamped–clamped block", "Staged allocation, first round", 120, 118, 120, 120, "2.35"),
    ("(iii) Clamped–clamped block", "Staged allocation, final chain", 120, 120, 120, 120, "4.89 (2.47)"),
    ("(iii) Clamped–clamped block", "Uniform held-rate schedule", 120, 114, 120, 120, "2.57"),
    ("(v) Near-degenerate section", "First pass", 120, 101, 119, 119, "1"),
    ("(v) Near-degenerate section", "First pass and one added stage", 120, 101, 119, 119, "1.27"),
    ("(v) Near-degenerate section", "Staged allocation, first round", 120, 112, 120, 120, "2.38"),
    ("(v) Near-degenerate section", "Staged allocation, final chain", 120, 120, 120, 120, "4.63 (2.76)"),
    ("(vi) L-bracket", "First pass", 120, 100, 100, 100, "1"),
    ("(vi) L-bracket", "First pass and one added stage", 120, 100, 118, 118, "1.27"),
    ("Held-out block", "First pass", 120, 112, 118, 120, "1"),
    ("Held-out block", "Staged allocation", 120, 120, 120, 120, "2.36"),
    ("Held-out L-bracket", "First pass", 120, 98, 98, 98, "1"),
    ("Held-out L-bracket", "Staged allocation", 120, 100, 110, 109, "2.37"),
    ("Held-out L-bracket", "Stage 6 re-solved, expensive paths", 120, 100, 100, 100, "3.9"),
)


def fig_readouts(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """원고 표 5의 그림 — 실행마다 계산된 그대로(빈 원), 감사 Λ 순 정렬(찬 원), 저장 스팬의 Rayleigh–Ritz(마름모, 행
    아래)의 정확 셀 비율과 첫 통과에 대한 비용. 학습 없는 판독이 비용 1에서 얻는 몫과 학습하는 수리가 더하는 몫을 한 장에서
    견준다. 모양이 부류를 싣고 색은 보조다."""
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    y, ticks, labels, heads = 0.0, [], [], []
    group = None
    for g, run, n, comp, reo, rr, cost in READOUTS:
        if g != group:
            y -= 0.55 if group is not None else 0.0
            heads.append((y, g))
            y -= 0.85
            group = g
        a, b = comp / n, reo / n
        ax.plot([a, b], [y, y], color="#b9b8b2", lw=1.6, zorder=2, solid_capstyle="round")
        ax.scatter([a], [y], s=34, marker="o", facecolor="white", edgecolor=INK_MUTED, linewidth=1.1, zorder=3)
        ax.scatter([b], [y], s=30, marker="o", color=C_DIAG, edgecolor="white", linewidth=0.5, zorder=4)
        if rr is not None:
            ax.scatter([rr / n], [y - 0.28], s=20, marker="D", color=C_QR, edgecolor="white", linewidth=0.4, zorder=4)
        ax.text(1.012, y, cost, fontsize=7.8, color=INK, va="center", ha="left", transform=ax.get_yaxis_transform())
        ticks.append(y)
        labels.append(run if n == 120 else f"{run} (of 960)")
        y -= 1.0
    for yh, g in heads:
        ax.text(-0.01, yh, g, fontsize=8.4, weight="bold", color=INK, va="center", ha="right",
                transform=ax.get_yaxis_transform())
    ax.text(1.012, 0.55, "Cost", fontsize=8.0, weight="bold", color=INK, va="center", ha="left",
            transform=ax.get_yaxis_transform())
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.9)
    ax.set_ylim(y + 0.3, 1.0)
    ax.set_xlim(0.54, 1.005)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Accurate cells", fontsize=9)
    handles = [plt.Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=INK_MUTED, ms=6,
                          label="As computed, stage order"),
               plt.Line2D([], [], ls="none", marker="o", color=C_DIAG, ms=6, label="Re-ordered by audit eigenvalue"),
               plt.Line2D([], [], ls="none", marker="D", color=C_QR, ms=5, label="Rayleigh–Ritz in the stored span")]
    ax.legend(handles=handles, fontsize=7.8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
              handletextpad=0.3, columnspacing=1.2)
    ax.tick_params(labelsize=8.2, colors=INK_MUTED, length=3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e3", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cfcfca")
    fig.tight_layout()
    return _save(fig, outdir, "p5_fig_readouts.png")


ALL = {"p5_fig_wall": fig_wall, "p5_fig_ladder": fig_ladder,
       "p5_fig_modes3d": fig_modes3d, "p5_fig_modes3d_plain": fig_modes3d_plain,
       "p5_fig_transition": fig_transition,
       "p5_fig_stage6": fig_stage6, "p5_fig_pipeline": fig_pipeline, "p5_fig_protocol": fig_protocol,
       "p5_fig_strong": fig_strong, "p5_fig_algebra": fig_algebra, "p5_fig_order_check": fig_order_check,
       "p5_fig_readouts": fig_readouts}


# ═════════════════════════════════════════════════════════════════════════════
# 지금 원고의 그림(2026-11-24부터) — `p5m_fig_*`. 위의 그림 함수와 `ALL`은 그대로 두어 앞 판의 그림이 재현되게 하고, 새 판은
# 새 함수와 `MANUSCRIPT` 사전으로 만든다. 용어: 구조 (i) = cantilever block, 초기 구성(가우스 격자족 250회 재추첨, 식 (2)) 대
# 재표본 구성(B 균등점 매 반복 재추첨, 식 (2)), 식 (3) = orthogonalization at storage, 사다리 = quadrature refinement test.
# 페이지 폭 190 mm(7.48 in)에서 1:1로 읽히도록 글자 7–8 pt로 그린다.
# ═════════════════════════════════════════════════════════════════════════════
M_W = 7.48                                 # 그림 폭(인치) = 190 mm
M_TITLE, M_LABEL, M_TICK, M_NOTE = 8.2, 7.8, 7.0, 6.8
M_PANEL = 9.0                              # 칸 글자(a, b, …) — r9.10부터 제목 대신
M_STRUCTURES = (("(i)", "Cantilever block"), ("(ii)", "Thick block"), ("(iii)", "Clamped–clamped block"),
                ("(iv)", "Square section"), ("(v)", "Near-degenerate section"), ("(vi)", "L-bracket"),
                ("(vii)", "Two-layer block"), ("(viii)", "T-bracket"))
M_USE_COLORS = (C_DIAG, C_EXACT, C_QR)    # 적분의 세 쓰임 ①②③ — 검증된 범주형 슬롯 1–3을 고정 순서로
E33_DIR = os.path.join("docs", "paper4-p5", "e33")


def _m_axes(ax, grid="both"):
    ax.tick_params(labelsize=M_TICK, colors=INK_MUTED, length=2.5, width=0.6)
    if grid:
        ax.grid(axis=grid, color="#e6e6e3", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#cfcfca")
        ax.spines[side].set_linewidth(0.7)


def _panel(ax, letter):
    """칸 글자만 굵게 둔다. 그림 안에는 제목·캡션을 넣지 않고 칸 제목의 내용은 캡션에 적는다(2026-12-22)."""
    ax.set_title(letter, fontsize=M_PANEL, fontweight="bold", color=INK, pad=5, loc="left")


def _badge(ax, x, y, n, color, r=0.021, size=7.6):
    """동그라미 번호(적분의 쓰임). 축 좌표, 원의 가로세로 비는 그림 비로 맞춘다."""
    from matplotlib.patches import Ellipse
    w, h = ax.figure.get_size_inches()
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * w / h, facecolor=color, edgecolor="white", lw=0.8, zorder=7,
                         clip_on=False))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=size, color="white", weight="bold", zorder=8,
            clip_on=False)


def m_fig_pipeline(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """순차 해석기의 한 단계와 수치 적분의 세 쓰임: ① 학습 몫의 변형률 에너지·질량을 적분하는 훈련 구적 Q,
    ② 같은 Q의 가중이 정하는 수축의 내적 W, ③ 학습에 쓰지 않는 감사 격자에서 보고하는 고유값과 구적 세분 시험. 단계 끝에는
    저장과 다음 단계, 마지막 단계 뒤에는 차수 검사와 학습 없는 판독이 온다. 자료를 읽지 않는 도식이다."""
    fig, ax = plt.subplots(figsize=(M_W, 3.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    c1, c2, c3 = M_USE_COLORS
    neutral = "#8a8984"
    fs = 6.6
    LX, LW = 0.065, 0.46
    RX, RW = 0.61, 0.375
    ax.text(LX, 0.99, "Training loop of stage k (k = 1, …, K + 1)", fontsize=M_LABEL, color=INK, weight="bold",
            va="top")
    # 왼쪽: 한 반복 — Q 추첨(①) → 망 → 수축(②, Q의 내적) → 학습 몫 → Adam, 다음 반복에서 Q를 다시 뽑는다
    _box(ax, LX, 0.795, LW, 0.135, "Training quadrature Q: B uniform points,\n"
         "redrawn at every iteration (initial configuration:\nGaussian family, redrawn every 250 iterations)", c1,
         face=_tint(c1, 0.9), size=fs)
    _box(ax, LX, 0.675, LW, 0.07, r"Raw output $\tilde{\mathbf{u}}_k = d(x)\,\mathbf{N}_k(x, y, z)$ on the points of Q",
         neutral, size=fs)
    _box(ax, LX, 0.445, LW, 0.175,
         "Deflation " + r"$\mathbf{u}_k = \tilde{\mathbf{u}}_k - \mathbf{\Phi}\boldsymbol{\alpha}$"
         + " in the inner product W of Q\n"
         + r"Eq. (2): $\boldsymbol{\alpha} = \mathbf{G}^{-1}\mathbf{\Phi}^{\mathsf{T}}\mathbf{W}\tilde{\mathbf{u}}_k$"
         + "  (projection in the current quadrature)\n"
         + r"Eq. (3): $\boldsymbol{\alpha} = \mathbf{D}^{-1}\mathbf{\Phi}^{\mathsf{T}}\mathbf{W}\tilde{\mathbf{u}}_k$"
         + "  (functions orthogonalized at storage)", c2, face=_tint(c2, 0.9), size=6.25)
    _box(ax, LX, 0.27, LW, 0.115,
         r"Training quotient $\Lambda_Q[\mathbf{u}_k] = a_Q(\mathbf{u}_k, \mathbf{u}_k)\,/\,(\mathbf{u}_k, \mathbf{u}_k)_Q$"
         + "\nof the deflated output; one Adam step", neutral, size=fs)
    mid = LX + LW / 2
    for y0, y1 in ((0.795, 0.745), (0.675, 0.62), (0.445, 0.385)):
        _arrow(ax, mid, y0, mid, y1)
    ax.annotate("", xy=(LX, 0.86), xytext=(LX, 0.33), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.0, connectionstyle="arc3,rad=-0.22"))
    ax.text(0.012, 0.595, "next iteration", fontsize=6.3, color=INK_MUTED, ha="center", va="center", rotation=90)
    _badge(ax, LX + LW, 0.795 + 0.135, 1, c1, r=0.017, size=7.0)
    _badge(ax, LX + LW, 0.445 + 0.175, 2, c2, r=0.017, size=7.0)
    # 오른쪽 위: 세 쓰임의 범례
    labs = ("training quadrature: strain energy and mass", "inner product of the deflation",
            "reported eigenvalue: audit grid, refinement test")
    for i, (lab, col) in enumerate(zip(labs, M_USE_COLORS)):
        yy = 0.945 - 0.058 * i
        _badge(ax, RX + 0.012, yy, i + 1, col, r=0.015, size=6.5)
        ax.text(RX + 0.034, yy, lab, fontsize=6.6, color=INK, va="center", ha="left")
    # 오른쪽: 단계 끝 — ③ 감사, 저장, 다음 단계
    _box(ax, RX, 0.585, RW, 0.13, "Store the output as column k of " + r"$\mathbf{\Phi}$"
         + "\n(raw for Eq. (2); orthogonalized on the\naudit grid for Eq. (3))", neutral, size=fs)
    _box(ax, RX, 0.255, RW, 0.165, "Audit grid, not used in the training loss:\naudit eigenvalue Λ; refinement test at four\n"
         "orders, Eq. (6), stable if s ≤ 10⁻³", c3, face=_tint(c3, 0.9), size=fs)
    _badge(ax, RX + RW, 0.255 + 0.165, 3, c3, r=0.017, size=7.0)
    gx = (LX + LW + RX) / 2
    _arrow(ax, LX + LW, 0.3275, RX, 0.3275)
    ax.text(gx, 0.352, "after\n20,000\nsteps", fontsize=6.0, color=INK_MUTED, ha="center", va="bottom",
            linespacing=1.1)
    _arrow(ax, RX + RW / 2, 0.42, RX + RW / 2, 0.585)
    _arrow(ax, RX, 0.66, LX + LW, 0.705)
    ax.text(gx, 0.725, "next\nstage", fontsize=6.0, color=INK_MUTED, ha="center", va="bottom", linespacing=1.1)
    # 아래: 마지막 단계 뒤 — 차수 검사, 판독
    _box(ax, LX, 0.025, LW, 0.13, "Order check, no reference: flag stage j when a later\n"
         "refinement-stable stage i ≤ K + 1 has " + r"$\Lambda_i < (1 - t)\,\Lambda_j$" + ",\nwith t = 0.05", INK_MUTED,
         face="#f4f4f1", size=fs)
    _box(ax, RX, 0.025, RW, 0.13, "Training-free readouts: reordering by audit\neigenvalue; Rayleigh–Ritz extraction "
         "in the\nspan of the stored outputs", INK_MUTED, face="#f4f4f1", size=fs)
    ex = RX + RW / 2
    ax.plot([ex, ex, mid], [0.255, 0.205, 0.205], color=INK_MUTED, lw=1.1, zorder=4, solid_capstyle="butt")
    _arrow(ax, mid, 0.205, mid, 0.15)
    ax.text((mid + ex) / 2, 0.212, "after stage K + 1", fontsize=6.3, color=INK_MUTED, ha="center", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    _arrow(ax, LX + LW, 0.09, RX, 0.09)
    return _save(fig, outdir, "p5m_fig_pipeline.png")


# 수축 층의 그림: (a)–(c)는 `fig_algebra`와 같은 자료(이름만 새 용어), (d)는 E33의 전향 시험(ζ₀).
M_ALGEBRA_STYLE = (("e32_b283_orth_mc", "Cantilever block, B = 283", "#86b6ef", "o"),
                   ("e15r", "Cantilever block, B = 1,134", C_DIAG, "o"),
                   ("e20r_b4", "Cantilever block, B = 4,536", "#104281", "o"),
                   ("e32_tb_orth_mc", "T-bracket, B = 1,651", C_QR, "D"))
E33_CALIB_NAMES = {"C1": "Cantilever block, B = 1,134", "C2": "Cantilever block, B = 283",
                   "C3": "T-bracket, B = 1,651", "C4": "Cantilever block, B = 4,536 (surrogate)"}
E33_NAMES = {"thick": "Thick block", "bilayer": "Two-layer block"}


def e33_chain_points(e33_dir: str = E33_DIR, min_stage: int = 3) -> list:
    """E33 주 규칙(chain)의 점 — (구조, 단계, ζ₀, 분류, 정확 시드, 센 시드). 단계 k는 단계 1..k−1이 모두 정확한 시드만 센다
    (등록 판정 스크립트 `paperC_E33_judgment.py`의 `chain_counts`와 같은 규칙). 단계 2(ζ₀ ≈ 10⁻³²)는 그리지 않는다."""
    acc = {(r["geometry"], int(r["stage"]), int(r["seed"])): r["accurate"] == "True"
           for r in _read_csv(e33_dir, "results.csv")}
    seeds = sorted({s for _, _, s in acc})
    out = []
    for p in _read_csv(e33_dir, "predictions_chain.csv"):
        g, k = p["structure"], int(p["stage"])
        if k < min_stage:
            continue
        kept = [s for s in seeds if all(acc[(g, j, s)] for j in range(1, k))]
        out.append((g, k, float(p["zeta0"]), p["cls"], int(sum(acc[(g, k, s)] for s in kept)), len(kept)))
    return out


def e33_calibration_points(e33_dir: str = E33_DIR) -> list:
    """보정 13점 — (실행 라벨, 단계, ζ₀, 정확 시드, 센 시드)."""
    return [(r["run"], int(r["stage"]), float(r["zeta0"]), int(r["accurate"]), int(r["n"]))
            for r in _read_csv(e33_dir, "calib_chain.csv")]


def m_fig_algebra(data_dir: str = DATA_DIR, outdir: str = FIG_DIR, e33_dir: str = E33_DIR) -> str:
    """수축 층 — (a) 저장 시 직교화한 함수의 훈련 표본 드리프트와 B(외팔 블록, T-브래킷은 빈 표식); (b) 같은 새 표본에서
    식 (3)과 식 (2)의 학습 몫 비와 잔차 질량 ζ, 띠 1 − c_eff ζ/(1 + ζ)(c_eff는 셀 평균에서 푼 계수, `algebra_band`); (c) 단계
    출력의 남은 질량(셀마다); (d) 잔차 질량 지표 ζ₀의 전향 시험 — 보정 13점(회색)과 E33의 두 구조 8점(검정, 분류된 점은 찬
    표식·예측 없음은 빈 표식), 문턱 τ_lo·τ_hi."""
    from matplotlib.ticker import NullFormatter
    recs = {t: _jsonl(data_dir, f"p5_neural_{t}_records.jsonl") for _, _, ts, te in ALGEBRA_RUNS for t in (ts, te) if t}
    mech = _read_csv(data_dir, "p5_exploit_e32_mechanism.csv")
    fig = plt.figure(figsize=(M_W, 7.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.0, 0.98], width_ratios=[1, 1.2], hspace=0.6, wspace=0.27)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])

    ax = ax_a
    base = [(B, ts) for g, B, ts, _ in ALGEBRA_RUNS if g == "Baseline"]
    lo4 = None
    for m, mk in ALGEBRA_MARKERS.items():
        pts = sorted((B, float(np.median([r["batch_offdiag"] for r in recs[ts] if r["mode"] == m]))) for B, ts in base)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C_DIAG, lw=1.2, marker=mk, ms=4.6,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(pts[-1][0] * 1.13, pts[-1][1], f"mode {m}", fontsize=M_NOTE, color=INK_MUTED, ha="left", va="center")
        tb = float(np.median([r["batch_offdiag"] for r in recs["e32_tb_orth_mc"] if r["mode"] == m]))
        ax.scatter([1651], [tb], marker=mk, s=22, facecolor="white", edgecolor=C_DIAG, linewidth=0.9, zorder=4)
        lo4 = pts[0][1] if m == 4 else lo4
    ref_B = np.array([283, 4536], dtype=float)
    ax.plot(ref_B, lo4 * 0.62 * np.sqrt(283 / ref_B), color=INK_MUTED, lw=0.9, ls="--", zorder=2)
    ax.text(300, 0.0092, "dashed: slope −1/2", fontsize=M_NOTE, color=INK_MUTED, ha="left", va="bottom")
    ax.scatter([], [], marker="o", s=20, facecolor="white", edgecolor=C_DIAG, label="T-bracket, B = 1,651")
    ax.legend(fontsize=M_NOTE, frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0.1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([283, 1134, 4536]); ax.set_xticklabels(["283", "1,134", "4,536"])
    ax.set_yticks([0.01, 0.02, 0.05, 0.1]); ax.set_yticklabels(["0.01", "0.02", "0.05", "0.1"])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(200, 11000); ax.set_ylim(0.008, 0.17)
    ax.set_xlabel("Training sample size B", fontsize=M_LABEL)
    ax.set_ylabel("Drift max$_{i≠j}$|$C_{ij}$|, seed median", fontsize=M_LABEL)
    _panel(ax, "a")

    ax = ax_b
    c_lo, c_hi = algebra_band(mech)
    zz = np.logspace(np.log10(ALGEBRA_ZETA_FLOOR), np.log10(200.0), 400)
    ax.fill_between(zz, 1.0 - c_hi * zz / (1.0 + zz), 1.0 - c_lo * zz / (1.0 + zz), color=INK_MUTED, alpha=0.12,
                    linewidth=0, zorder=1)
    ax.text(1.6, 0.86, f"band: 1 − c$_{{\\rm eff}}$ζ/(1 + ζ),\nc$_{{\\rm eff}}$ = {c_lo:.2f} to {c_hi:.2f}",
            fontsize=M_NOTE, color=INK_MUTED, ha="left", va="center", linespacing=1.3)
    for src, label, color, mk in M_ALGEBRA_STYLE:
        rs = [r for r in mech if r["source"] == src and int(r["stage"]) >= 4]
        x = np.array([max(float(r["leak_mean"]), ALGEBRA_ZETA_FLOOR) for r in rs])
        y = np.array([float(r["ratio_mean"]) for r in rs])
        a = np.array([r["accurate"] == "True" for r in rs])
        s = 12 if mk == "o" else 10
        ax.scatter(x[a], y[a], s=s, marker=mk, color=color, edgecolor="white", linewidth=0.25, alpha=0.95, zorder=3)
        ax.scatter(x[~a], y[~a], s=s, marker=mk, facecolor="white", edgecolor=color, linewidth=0.75, zorder=3)
        ax.scatter([], [], s=s, marker=mk, color=color, label=label)
    ax.axhline(1.0, color="#cfcfca", lw=0.8, zorder=1)
    ax.axvline(1.0, color=INK_MUTED, lw=0.8, ls=":", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(ALGEBRA_ZETA_FLOOR * 0.6, 200.0)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1.0, 1e2])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=6.4, frameon=False, loc="lower left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("Residual mass ζ, relative to the exactly subtracted output", fontsize=M_LABEL)
    ax.set_ylabel("Training quotient, Eq. (3) / Eq. (2)", fontsize=M_LABEL)
    _panel(ax, "b")

    ax = ax_c
    rng = np.random.default_rng(5)
    xt, xl, x0 = [], [], 0.0
    names = {"Baseline": "Cantilever block"}
    for g, B, ts, te in ALGEBRA_RUNS:
        for m in (4, 5, 6):
            for tag, color, dx in ((te, C_EXACT, -0.17), (ts, C_DIAG, 0.17)):
                if tag is None:
                    continue
                rs = [r for r in recs[tag] if r["mode"] == m]
                y = np.array([max(float(r["projected_mass_fraction"]), 1e-5) for r in rs])
                a = np.array([_acc(r) for r in rs])
                xx = x0 + dx + rng.uniform(-0.09, 0.09, size=len(rs))
                ax.scatter(xx[a], y[a], s=8, marker=ALGEBRA_MARKERS[m], color=color, edgecolor="white", linewidth=0.25,
                           alpha=0.9, zorder=3)
                ax.scatter(xx[~a], y[~a], s=8, marker=ALGEBRA_MARKERS[m], facecolor="white", edgecolor=color,
                           linewidth=0.65, zorder=3)
            xt.append(x0); xl.append(str(m))
            x0 += 1.0
        ax.text(x0 - 2.0, 2.4, f"{names.get(g, g)}, B = {B:,}", fontsize=M_NOTE, color=INK, ha="center", va="bottom")
        x0 += 0.6
    ax.axhline(ALGEBRA_MASS_LINE, color=INK_MUTED, lw=0.8, ls=":", zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(1e-4 * 0.8, 7.0)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xt); ax.set_xticklabels(xl)
    ax.set_xlim(-0.6, x0 - 0.9)
    ax.set_xlabel("Mode of the stage", fontsize=M_LABEL)
    ax.set_ylabel("Remaining mass χ", fontsize=M_LABEL)
    _panel(ax, "c")
    handles = [plt.Line2D([], [], ls="none", marker="o", color=C_DIAG, ms=4,
                          label="Orthogonalization at storage, Eq. (3)"),
               plt.Line2D([], [], ls="none", marker="o", color=C_EXACT, ms=4,
                          label="Projection in the current quadrature, Eq. (2)"),
               plt.Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=INK_MUTED, ms=4,
                          label="Hollow: inaccurate cell")]
    ax.legend(handles=handles, fontsize=M_NOTE, frameon=False, loc="upper center", ncol=3, handletextpad=0.2,
              bbox_to_anchor=(0.5, -0.2), columnspacing=1.4)

    ax = ax_d
    with open(os.path.join(e33_dir, "thresholds_chain.json"), encoding="utf-8") as f:
        thr = json.load(f)
    lo_t, hi_t = float(thr["tau_lo"]), float(thr["tau_hi"])
    x_lo, x_hi = 2e-10, 5e-2
    ax.axvspan(x_lo, lo_t, color=_tint(C_DIAG, 0.93), lw=0, zorder=0)
    ax.axvspan(hi_t, x_hi, color=_tint(C_EXACT, 0.92), lw=0, zorder=0)
    sci = lambda v: f"{v / 10 ** np.floor(np.log10(v)):.1f} × 10$^{{{int(np.floor(np.log10(v)))}}}$"
    ax.axvline(lo_t, color=INK, lw=0.9, ls="--", zorder=2)
    ax.axvline(hi_t, color=INK, lw=0.9, ls="--", zorder=2)
    ax.text(lo_t / 1.25, 1.115, f"τ$_{{\\rm lo}}$ = {sci(lo_t)}", fontsize=M_NOTE, color=INK, ha="right", va="center")
    ax.text(hi_t * 1.25, 1.115, f"τ$_{{\\rm hi}}$ = {sci(hi_t)}", fontsize=M_NOTE, color=INK, ha="left", va="center")
    ax.text(4e-8, 0.66, "predicted safe\n(at least 0.90 accurate)", fontsize=M_NOTE, color=C_DIAG, ha="center",
            va="center", linespacing=1.2)
    ax.text(5.5e-3, 0.66, "predicted failing\n(at most 0.50 accurate)", fontsize=M_NOTE, color=C_EXACT, ha="center",
            va="center", linespacing=1.2)
    for yv in (thr["SAFE"], thr["FAIL"]):
        ax.axhline(float(yv), color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    cal = e33_calibration_points(e33_dir)
    ax.scatter([p[2] for p in cal], [p[3] / p[4] for p in cal], s=22, marker="o", color="#9a9892", edgecolor="white",
               linewidth=0.4, zorder=3)
    pts = e33_chain_points(e33_dir)
    for g, k, z, cls, acc_n, n in pts:
        mk = "D" if g == "thick" else "^"
        filled = cls in ("safe", "fail")
        ax.scatter([z], [acc_n / n], s=30 if mk == "^" else 22, marker=mk, color=INK if filled else "white",
                   edgecolor=INK, linewidth=0.9, zorder=4)
    notes = {("bilayer", 6): ("two-layer, stage 6:\n0 of 10 accurate", (1.1e-3, 0.40), "left"),
             ("bilayer", 5): ("two-layer, stage 5:\n10 of 20 accurate", (4.5e-5, 0.33), "right"),
             ("thick", 5): ("thick, stage 5:\n17 of 20 accurate", (4.5e-5, 0.76), "right")}
    for g, k, z, cls, acc_n, n in pts:
        if (g, k) in notes:
            txt, xy, ha = notes[(g, k)]
            ax.annotate(txt, xy=(z, acc_n / n), xytext=xy, fontsize=6.4, color=INK, ha=ha, va="center", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.6, shrinkA=1, shrinkB=3))
    handles = [plt.Line2D([], [], ls="none", marker="o", color="#9a9892", ms=4.4,
                          label="Calibration: cantilever block and T-bracket, 13 stages"),
               plt.Line2D([], [], ls="none", marker="D", color=INK, ms=4, label="Thick block"),
               plt.Line2D([], [], ls="none", marker="^", color=INK, ms=4.6, label="Two-layer block"),
               plt.Line2D([], [], ls="none", marker="D", markerfacecolor="white", markeredgecolor=INK, ms=4,
                          label="Open: between the thresholds, no prediction")]
    ax.legend(handles=handles, fontsize=M_NOTE, frameon=False, loc="upper center", ncol=2, handletextpad=0.2,
              bbox_to_anchor=(0.5, -0.2), columnspacing=1.4)
    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(-0.06, 1.17)
    ax.set_yticks([0, 0.5, 0.9, 1.0])
    ax.set_yticklabels(["0", "0.50", "0.90", "1"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Residual-mass index ζ₀ of the consistent solution, seed median", fontsize=M_LABEL)
    ax.set_ylabel("Accurate fraction\nof counted seeds", fontsize=M_LABEL)
    _panel(ax, "d")
    for a in (ax_a, ax_b, ax_c, ax_d):
        _m_axes(a)
    return _save(fig, outdir, "p5m_fig_algebra.png")


def m_fig_order_check(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """순서 검사 — `fig_order_check`와 같은 자료(`p5_posthoc_order_drops.csv`)를 190 mm 폭으로. 단계마다 뒤의
    세분 안정 단계 가운데 가장 깊은 하강 1 − Λ_later/Λ_stage: (a) 전 구간, (b) 0 근처(등록 문턱 t = 0.05, 식 (9)의 조건부 문턱
    0.0528, 0.01). 행과 마커가 부류를 싣고 색은 보조다."""
    groups = _order_rows(data_dir)
    rng = np.random.default_rng(7)
    n = len(groups)
    fig, axes = plt.subplots(1, 2, figsize=(M_W, 3.05), sharey=True, gridspec_kw={"width_ratios": [1.1, 1]})
    pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v) > 1e-12 else "0")
    for ax, (lo, hi) in zip(axes, (ORDER_FULL, ORDER_ZOOM)):
        if ax is axes[1]:
            ax.axvspan(0.0, ORDER_T, color=BAND, alpha=0.55, lw=0, zorder=0)
        for i, (name, x, color, marker, filled) in enumerate(groups):
            y = n - 1 - i
            inside = (x >= lo) & (x <= hi)
            yy = y + rng.uniform(-0.22, 0.22, size=int(inside.sum()))
            ax.scatter(x[inside], yy, s=10, marker=marker, color=color if filled else "white",
                       edgecolor=color if not filled else "white", linewidth=0.8 if not filled else 0.3,
                       alpha=0.85, zorder=3)
            n_left, n_right = int((x < lo).sum()), int((x > hi).sum())
            if n_left:
                ax.text(lo + 0.004 * (hi - lo), y + 0.38, f"◂ {n_left} further left", fontsize=6.2, color=INK_MUTED,
                        ha="left", va="center")
            if n_right:
                ax.text(hi - 0.004 * (hi - lo), y, f"{n_right} ▸", fontsize=6.2, color=INK_MUTED, ha="right",
                        va="center")
        ax.axvline(0.0, color="#cfcfca", lw=0.8, zorder=1)
        ax.axvline(ORDER_T, color=INK, lw=1.0, zorder=2)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(pct)
        ax.set_xlabel("Deepest drop 1 − Λ$_{later}$ / Λ$_{stage}$", fontsize=M_LABEL)
    ax = axes[1]
    ax.axvline(0.01, color=INK_MUTED, lw=0.9, ls=":", zorder=2)
    ax.axvline(ORDER_T_CERT, color=INK, lw=0.9, ls="--", zorder=2)
    top = n - 0.02
    ax.text(0.01 - 0.0012, n - 1.4, "0.01", fontsize=6.4, color=INK_MUTED, ha="right", va="center")
    ax.text(ORDER_T - 0.0015, top, "t = 0.05", fontsize=6.4, color=INK, ha="right", va="top")
    ax.text(ORDER_T_CERT + 0.0015, top, "certifies\ne$_λ$ > 0.05", fontsize=6.4, color=INK, ha="left", va="top")
    ax.text(0.031, -0.72, "≤ t:\nnot flagged", fontsize=6.2, color=INK_MUTED, ha="center", va="center")
    axes[0].text(ORDER_T + 0.012, top, "t = 0.05", fontsize=6.4, color=INK, ha="left", va="top")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([f"{g[0]} ({len(g[1])})" for g in groups][::-1], fontsize=M_TICK)
    axes[0].set_ylim(-1.0, n + 0.05)
    _panel(axes[0], "a")
    _panel(axes[1], "b")
    for a in axes:
        _m_axes(a, grid="x")
    fig.tight_layout(w_pad=0.6)
    return _save(fig, outdir, "p5m_fig_order_check.png")


# 재표본 구성의 구조별 판독. 수는 커밋된 산출물에서 읽는다: 단계 순서·정렬은 `p5_posthoc.json`의
# order_check(first_pass, original), Rayleigh–Ritz는 `p5_exploit_rr_first_pass_e28a.json`(보충 표 S25와 같은 값).
M_RR_KEYS = {"(i)": "first (i)", "(ii)": "first (ii)", "(iii)": "first (iii)", "(iv)": "first (iv)",
             "(v)": "first (v)", "(vi)": "first (vi)", "(vii)": "first (vii)", "(viii)": "first (viii) raw"}
M_OC_KEYS = {"(viii)": "(viii) raw"}


def m_readout_rows(data_dir: str = DATA_DIR) -> list:
    """(라벨, 셀 수, 계산된 그대로, 정렬, RR, RR 안정) — 여덟 구조의 합, 초기 구성의 합, 구조별 재표본 구성."""
    with open(os.path.join(data_dir, "p5_posthoc.json"), encoding="utf-8") as f:
        oc = json.load(f)["order_check"]
    with open(os.path.join(data_dir, "p5_exploit_rr_first_pass_e28a.json"), encoding="utf-8") as f:
        rr = json.load(f)
    per = []
    for key, name in M_STRUCTURES:
        v = oc["first_pass"]["ladders"][M_OC_KEYS.get(key, key)]
        r = rr[M_RR_KEYS[key]]
        if r["first_accurate"] != v["accurate"] or r["sorted_accurate"] != v["reordered_accurate"]:
            raise ValueError(f"{key}: order_check와 RR 판독의 계산된 그대로·정렬 수가 다르다")
        per.append((f"{key} {name}", 120, v["accurate"], v["reordered_accurate"], r["rr_accurate"],
                    r["rr_accurate_stable"]))
    tot = tuple(sum(p[i] for p in per) for i in range(1, 6))
    orig = {k: v for k, v in oc["original"]["ladders"].items() if k != "(viii) normalized"}
    o = (sum(v["cells"] for v in orig.values()), sum(v["accurate"] for v in orig.values()),
         sum(v["reordered_accurate"] for v in orig.values()), None, None)
    return [("Initial configuration", *o), ("Resampled configuration", *tot)] + per


def m_fig_readouts(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """재표본 구성의 정확 셀 비율: 단계 순서 그대로(빈 원), 감사 고유값 순 정렬(찬 원), 저장 출력의 스팬에서
    Rayleigh–Ritz 추출(마름모, 행 아래). 위 두 행은 여덟 구조의 합(960셀; 초기 구성은 단계 순서와 정렬만), 아래는 구조별(120셀).
    오른쪽 열에 세 수를 글자로 적는다. 비용 열은 없다."""
    rows = m_readout_rows(data_dir)
    fig, ax = plt.subplots(figsize=(M_W, 3.75))
    y, ticks, labels = 0.0, [], []
    heads = []
    for i, (lab, n, comp, reo, rr_, rrs) in enumerate(rows):
        if i == 0:
            heads.append((y, "Eight structures (960 cells)")); y -= 0.85
        if i == 2:
            y -= 0.45; heads.append((y, "Resampled configuration (120 cells each)")); y -= 0.85
        a, b = comp / n, reo / n
        ax.plot([a, b], [y, y], color="#b9b8b2", lw=1.4, zorder=2, solid_capstyle="round")
        ax.scatter([a], [y], s=24, marker="o", facecolor="white", edgecolor=INK_MUTED, linewidth=1.0, zorder=3)
        ax.scatter([b], [y], s=20, marker="o", color=C_DIAG, edgecolor="white", linewidth=0.4, zorder=4)
        if rr_ is not None:
            ax.scatter([rr_ / n], [y - 0.27], s=13, marker="D", color=C_QR, edgecolor="white", linewidth=0.3, zorder=4)
        nums = f"{comp:,} / {reo:,}" + ("" if rr_ is None else f" / {rr_:,}")
        ax.text(1.015, y, nums, fontsize=M_TICK, color=INK, va="center", ha="left", transform=ax.get_yaxis_transform())
        ticks.append(y); labels.append(lab)
        y -= 1.0
    for yh, g in heads:
        ax.text(-0.005, yh, g, fontsize=M_TICK + 0.4, weight="bold", color=INK, va="center", ha="right",
                transform=ax.get_yaxis_transform())
    ax.text(1.015, heads[0][0], "As computed / reordered /\nRayleigh–Ritz", fontsize=6.4, color=INK_MUTED,
            va="center", ha="left", transform=ax.get_yaxis_transform(), linespacing=1.15)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=M_TICK)
    ax.set_ylim(y + 0.35, 0.55)
    ax.set_xlim(0.5, 1.005)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Accurate cells", fontsize=M_LABEL)
    handles = [plt.Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=INK_MUTED, ms=5,
                          label="As computed, in stage order"),
               plt.Line2D([], [], ls="none", marker="o", color=C_DIAG, ms=5, label="Reordered by audit eigenvalue"),
               plt.Line2D([], [], ls="none", marker="D", color=C_QR, ms=4, label="Rayleigh–Ritz in the stored span")]
    ax.legend(handles=handles, fontsize=M_NOTE, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
              handletextpad=0.3, columnspacing=1.2)
    _m_axes(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.33, right=0.80, top=0.90, bottom=0.12)
    return _save(fig, outdir, "p5m_fig_readouts.png")


# E1 — L-브래킷, 초기 구성. 자료: `p5_exploit.e1_lbracket_profile`의 세 CSV와 실행 기록(e21lb_exact).
E1_FIG_TAG = "e21lb_exact"
E1_FIG_MODE = 4
E1_FIG_SEED = None            # None이면 프로파일 CSV에 든 그 모드의 첫 시드(요약의 `profile_seed_roles` 참고)
E1_PARTS = (("in_membrane", "membrane", C_EXACT, "-"), ("in_bending", "bending", C_DIAG, "-"),
            ("out", "out-of-plane", "#8a8984", (0, (3, 2))))


def _e1_profile(data_dir, mode, seed, arm=1):
    rows = [r for r in _read_csv(data_dir, "p5_exploit_e1_lbracket_profile.csv") if int(r["mode"]) == mode
            and int(r["arm"]) == arm]
    net = [r for r in rows if r["source"] == "network" and int(r["seed"]) == seed]
    fem = [r for r in rows if r["source"] == "fem"]
    col = lambda rs, k: np.array([float(r[k]) for r in rs])
    return col(net, "s"), {k: col(net, k) for k in ("total",) + STRAIN_PARTS_FIG}, col(fem, "s"), col(fem, "total")


STRAIN_PARTS_FIG = ("in_membrane", "in_bending", "out", "cross")


def _l_outline(ax, g, **kw):
    L, b, a = float(g["L"]), float(g["b"]), float(g["a"])
    ring = [(0.0, 0.0), (L, 0.0), (L, b + a), (L - b, b + a), (L - b, b), (0.0, b), (0.0, 0.0)]
    ax.plot([p[0] for p in ring], [p[1] for p in ring], **kw)


def m_fig_lbracket(data_dir: str = DATA_DIR, outdir: str = FIG_DIR, seed=None, mode: int = E1_FIG_MODE) -> str:
    """L-브래킷(초기 구성: 가우스 격자족, 250회마다 재추첨, 식 (2)). (a) 평면 모양과 (b)의 선, 참조 FEM 모드
    4·6의 형상; (b) 한 시드의 모드 4 단계 함수(마지막 훈련 격자의 정확 사영 계수로 고정)의 첫 팔 위 단위 길이당 변형률 에너지
    (단위 질량당)와 막·굽힘·면외 몫, 마지막 훈련 격자의 팔 방향 Gauss 절점, 같은 선의 FEM 모드; (c) 모드 4의 20 시드에서 훈련
    격자 고유값과 감사 고유값(참조 λ₄로 나눔)."""
    from matplotlib.ticker import NullFormatter
    with open(os.path.join(data_dir, "manifest_p5_exploit_e1_lbracket.json"), encoding="utf-8") as f:
        man = json.load(f)
    if seed is None:
        seed = E1_FIG_SEED if E1_FIG_SEED is not None else int(man["profile_seeds"][str(mode)][0])
    seed = int(seed)
    with open(os.path.join(data_dir, "p5_reference_e21_lbracket.json"), encoding="utf-8") as f:
        ref = json.load(f)
    g = ref["geometry"]
    lamref = {int(m["mode"]): float(m["lam_star"]) for m in ref["modes"]}
    chars = {int(m["mode"]): (m["character"], m["dominant"]) for m in ref["modes"]}
    recs = [r for r in _jsonl(data_dir, f"p5_neural_{E1_FIG_TAG}_records.jsonl") if r["mode"] == mode]
    summ = {(int(r["mode"]), int(r["seed"]), int(r["arm"])): r for r in _read_csv(data_dir,
                                                                                   "p5_exploit_e1_lbracket_summary.csv")}
    fig = plt.figure(figsize=(M_W, 4.85))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.82, 1.25], width_ratios=[1.0, 1.0, 1.0], hspace=0.38, wspace=0.32)
    # (a) 평면 모양
    ax = fig.add_subplot(gs[0, 0])
    _l_outline(ax, g, color=INK, lw=1.0)
    L, b, a, h = (float(g[k]) for k in ("L", "b", "a", "h"))
    ax.fill_between([-0.035, 0.0], [-0.02, -0.02], [b + 0.02, b + 0.02], color=CLAMP, lw=0)
    ax.plot([0.0, L - b], [b / 2, b / 2], color=C_EXACT, lw=1.6, solid_capstyle="butt")
    ax.text((L - b) / 2, b / 2 - 0.025, "first arm: line of (b)", fontsize=6.4, color=C_EXACT, ha="center", va="top")
    ax.annotate("", xy=(0.0, -0.07), xytext=(L - b, -0.07), arrowprops=dict(arrowstyle="<->", color=INK_MUTED, lw=0.7))
    ax.text((L - b) / 2, -0.085, "0.80", fontsize=6.4, color=INK_MUTED, ha="center", va="top")
    ax.annotate("", xy=(L + 0.06, b), xytext=(L + 0.06, b + a), arrowprops=dict(arrowstyle="<->", color=INK_MUTED, lw=0.7))
    ax.text(L + 0.075, b + a / 2, "0.50", fontsize=6.4, color=INK_MUTED, ha="left", va="center", rotation=90)
    ax.annotate("", xy=(L - b, b + a + 0.05), xytext=(L, b + a + 0.05),
                arrowprops=dict(arrowstyle="<->", color=INK_MUTED, lw=0.7))
    ax.text(L - b / 2, b + a + 0.065, "0.20", fontsize=6.4, color=INK_MUTED, ha="center", va="bottom")
    ax.text(0.03, b + 0.25, "thickness 0.10\nclamped at x = 0", fontsize=6.4, color=INK_MUTED, ha="left", va="center")
    ax.set_xlim(-0.06, 1.16); ax.set_ylim(-0.17, 0.86)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(a) Plan view and reference modes", fontsize=M_TITLE, color=INK, pad=3, loc="left")
    # (a) FEM 모드 4·6 — 도감과 같은 3D 그림(지배 성분 부류의 색)
    shp = {}
    for r in _read_csv(data_dir, "p5_exploit_e1_lbracket_shapes.csv"):
        shp.setdefault((int(r["mode"]), int(r["block"])), []).append(
            [float(r[k]) for k in ("x", "y", "z", "ux", "uy", "uz")])
    from ..drivers import run_p5 as rp
    blocks = rp.render_blocks(g)
    cls_color = {"z": C_ZDOM, "y": C_YDOM, "x": C_XDOM}
    for j, m in enumerate((4, 6)):
        ax3 = fig.add_subplot(gs[0, j + 1], projection="3d")
        ax3.patch.set_alpha(0.0)
        A = [np.array(shp[(m, i)]) for i in range(len(blocks))]
        amp = max(float(np.abs(x[:, 3:]).max()) for x in A)
        F = np.concatenate([_block_faces((x[:, :3] + x[:, 3:] / amp * ATLAS_AMP).reshape(*bk[2], 3), frozenset(inner))
                            for x, bk, inner in zip(A, blocks, L_INNER_FACES)])
        ax3.add_collection3d(Poly3DCollection(F, facecolors=_shaded(F, cls_color[chars[m][1]]), edgecolors="none",
                                              linewidths=0))
        for p_, q_ in _outline_edges(g):
            ax3.plot(*zip(p_, q_), color=OUTLINE, lw=0.4, ls=(0, (2, 2)))
        pad = 0.03
        ax3.add_collection3d(Poly3DCollection([np.array([[0, -pad, -pad], [0, b + pad, -pad], [0, b + pad, h + pad],
                                                         [0, -pad, h + pad]])],
                                              facecolors=CLAMP, edgecolors=CLAMP_EDGE, linewidths=0.4, alpha=0.9))
        (x0, x1), (y0, y1), (z0, z1) = ATLAS_ROW_LIMITS["e21_lbracket"]
        ax3.set_xlim(x0, x1); ax3.set_ylim(y0, y1); ax3.set_zlim(z0, z1)
        ax3.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=1.25)
        ax3.set_proj_type("ortho")
        ax3.view_init(elev=ATLAS_ROW_VIEW["e21_lbracket"][0], azim=ATLAS_ROW_VIEW["e21_lbracket"][1])
        ax3.set_axis_off()
        ch, dom = chars[m]
        ax3.text2D(0.5, 0.0, f"Mode {m}: {ch} ({dom}), λ$_{m}$ = {lamref[m]:.3f}", transform=ax3.transAxes,
                   fontsize=M_LABEL, color=INK, ha="center", va="top")
    # (b) 첫 팔의 단위 길이당 에너지
    ax = fig.add_subplot(gs[1, :2])
    s, parts, sf, ef = _e1_profile(data_dir, mode, seed)
    ax.plot(s, parts["total"], color="#bdbcb6", lw=2.6, zorder=2, label="total")
    for k, lab, col, ls in E1_PARTS:
        y = np.where(parts[k] > 0, parts[k], np.nan)
        ax.plot(s, y, color=col, lw=0.9, ls=ls, zorder=3, label=lab)
    ax.plot(sf, ef, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=3, label=f"FEM mode {mode}")
    nodes = np.array(man["last_grid_nodes"][f"m{mode}_arm1"], float)
    en = np.interp(nodes, s, parts["total"])
    ax.scatter(nodes, en, s=16, marker="o", facecolor="white", edgecolor=INK, linewidth=0.8, zorder=4,
               label="Gauss nodes of the last training grid")
    ax.set_yscale("log")
    ylo = max(float(np.nanmin(np.where(parts["in_bending"] > 0, parts["in_bending"], np.nan))) * 0.5,
              float(np.max(parts["total"])) * 1e-7)
    ax.set_ylim(ylo, float(np.max(parts["total"])) * 3.0)
    for xn in nodes:
        ax.axvline(xn, color="#e1e0d9", lw=0.6, zorder=1)
    ax.set_xlim(0.0, L - b)
    ax.set_xlabel("Position x along the first arm (clamped end at 0, corner at 0.8)", fontsize=M_LABEL)
    ax.set_ylabel("Strain energy per unit\nlength and unit mass", fontsize=M_LABEL)
    srow = summ[(mode, seed, 1)]
    ax.set_title(f"(b) Mode {mode}, seed {seed}: energy along the first arm", fontsize=M_TITLE, color=INK, pad=5,
                 loc="left")
    ax.legend(fontsize=6.3, frameon=False, loc="upper right", ncol=2, handlelength=1.8, columnspacing=0.8,
              borderaxespad=0.1)
    _m_axes(ax, grid=False)
    ax.yaxis.set_minor_formatter(NullFormatter())
    # (c) 20 시드의 훈련 격자 고유값과 감사 고유값
    ax = fig.add_subplot(gs[1, 2])
    lr = lamref[mode]
    rs = sorted(recs, key=lambda r: r["Lam"] / r["Lam_train"])
    xs = np.arange(len(rs))
    tr = np.array([r["Lam_train"] / lr for r in rs]); au = np.array([r["Lam"] / lr for r in rs])
    for x_, t_, a_ in zip(xs, tr, au):
        ax.plot([x_, x_], [t_, a_], color="#cfcfca", lw=1.0, zorder=2)
    ax.scatter(xs, tr, s=16, marker="o", facecolor="white", edgecolor=C_EXACT, linewidth=0.9, zorder=3,
               label="training grid")
    ax.scatter(xs, au, s=14, marker="o", color=C_DIAG, edgecolor="white", linewidth=0.3, zorder=3,
               label="audit grid")
    k = [i for i, r in enumerate(rs) if int(r["seed"]) == seed][0]
    ax.plot([k, k], [tr[k], au[k]], color=INK, lw=1.0, zorder=2)
    ax.scatter([k, k], [tr[k], au[k]], s=60, marker="o", facecolor="none", edgecolor=INK, linewidth=0.8, zorder=4,
               label=f"seed {seed}, shown in (b)")
    ax.axhline(1.0, color=INK, lw=0.8, ls="--", zorder=1)
    ax.text(len(rs) - 0.5, 1.12, f"λ$_{mode}$", fontsize=6.6, color=INK, ha="right", va="bottom")
    l1 = lamref[1] / lr
    ax.axhline(l1, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(len(rs) - 0.5, l1 * 1.12, "λ$_1$", fontsize=6.6, color=INK_MUTED, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("Seeds, by audit-to-training ratio", fontsize=M_LABEL)
    ax.set_ylabel(f"Eigenvalue / λ$_{mode}$", fontsize=M_LABEL)
    n_below = int(sum(1 for r in recs if r["Lam_train"] < r["Lam_ref"]))
    med = float(np.median([r["Lam"] / r["Lam_train"] for r in recs]))
    ax.set_title(f"(c) Mode {mode}, {len(recs)} seeds", fontsize=M_TITLE, color=INK, pad=5, loc="left")
    ax.legend(fontsize=6.3, frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2,
              title=f"{n_below} of {len(recs)} training values below λ$_{mode}$\nmedian audit/training ratio: {med:.0f}",
              title_fontsize=6.3, alignment="left")
    ax.set_ylim(0.006, 5000)
    _m_axes(ax, grid="y")
    ax.yaxis.set_minor_formatter(NullFormatter())
    return _save(fig, outdir, "p5m_fig_lbracket.png")


# 보충 그림에 다시 쓰는 앞 판의 그림 가운데 옛 용어가 든 것 — 그린 뒤 글자만 바꿔 `p5m_` 이름으로 저장한다(원 함수·`ALL`은 그대로).
M_RELABEL = {
    "p5m_fig_ladder": (fig_ladder, (("(b) Ladder tail spread per cell", "(b) Tail spread of the refinement test"),
                                    ("Ladder tail spread s", "Tail spread s"))),
    "p5m_fig_modes3d_plain": (fig_modes3d_plain, (("Baseline", "Cantilever"), ("Two layers", "Two-layer"))),
}


def _relabel_render(name: str, data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """원 함수를 그대로 부르되 저장 직전에 글자를 바꾸고 `name`.png로 저장한다 — 원 파일 이름은 쓰지 않는다."""
    import matplotlib.text as mtext
    fn, mapping = M_RELABEL[name]
    g = globals()
    orig = g["_save"]

    def patched(fig, od, _old_name):
        for t in fig.findobj(mtext.Text):
            txt = t.get_text()
            for a_, b_ in mapping:
                txt = txt.replace(a_, b_)
            t.set_text(txt)
        return orig(fig, outdir, f"{name}.png")

    g["_save"] = patched
    try:
        return fn(data_dir, outdir)
    finally:
        g["_save"] = orig


def m_fig_ladder(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    return _relabel_render("p5m_fig_ladder", data_dir, outdir)


def m_fig_modes3d_plain(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    return _relabel_render("p5m_fig_modes3d_plain", data_dir, outdir)


MANUSCRIPT = {"p5m_fig_pipeline": m_fig_pipeline, "p5m_fig_lbracket": m_fig_lbracket, "p5m_fig_algebra": m_fig_algebra,
              "p5m_fig_order_check": m_fig_order_check, "p5m_fig_readouts": m_fig_readouts,
              "p5m_fig_ladder": m_fig_ladder, "p5m_fig_modes3d_plain": m_fig_modes3d_plain}


# L-브래킷의 두 실패. 위 줄은 (a) 초기 구성에서 모드 4의 20 시드 훈련·감사 고유값, (b) 한 시드의 첫 팔
# 위 에너지(`p5_exploit.e1_lbracket_profile`)다. 아래 줄 (c)는 전체 폭에 치수를 적은 L-브래킷, 요청한 FEM 모드 6, 재표본 구성의
# 단계 6 출력(`p5_exploit.e1_lbracket_stage6`)을 FEM 후처리처럼 — 변위 크기 색, 렌더 격자선(FEM 망이 아니다), 변형 전 모양 —
# 그리고, 두 점의 운동 방향을 양방향 화살표로 단다(모드의 부호는 임의). 평면도 칸은 (c)의 치수로 옮겼다(2026-11-24).
# (a)·(b)의 그리기는 `m_fig_lbracket`과 같다.
# 2026-11-25: 같은 L-브래킷에서 두 실패가 고쳐지는 모습을 더한다 — (a)에 재표본 구성의 같은
# 시드 감사 고유값(마름모), 넷째 줄 (d)에 단계 하나를 더한 실행(E29, `p5_exploit.e1_lbracket_stage7`)의 순서 검사, 재정렬로
# 순위 6이 된 (c) 시드의 단계 7 출력((c)의 FEM 모드 6 바로 아래), 여섯 단계 대 일곱 출력 재정렬의 수. 위 세 줄의 인치 배치는
# 그 전 판 그대로다.
E1S6_FIG_TARGET = 8
E1S6_FIG_AMP = 0.10                          # 칸마다 최대 변위를 길이의 10 %로
E1S6_FIG_ARROW = 0.30                        # 방향 화살표의 길이
E1S6_FIG_VIEW = (35, -60)                    # (고도각, 방위각), 정사영
E1S6_FIG_LIMITS = ((-0.06, 1.16), (-0.16, 0.84), (-0.10, 0.24))
E1S6_FIG_POINTS = ((1.0, 0.7, 0.1), (0.45, 0.0, 0.1))   # 둘째 팔 바깥 자유단 모서리(모드 6의 최대), 첫 팔 바깥 모서리 x = 0.45
E1S6_FIG_CMAP = "viridis"                    # 순차·지각 균일(무지개 대신)
C_FLAG = "#e34948"                           # 단계 출력이 요청 모드와 다르게 움직이는 점
GEOM_FACE = "#d9d8d3"
E1S6_FIG_H = 6.8                             # 그림 높이(in) — (d)를 더했다(r8.4는 4.4)
E1S6_FIG_ROWS = (0.528, 3.916)               # (a)–(c) 격자의 위·아래 끝을 그림 위에서 잰 in(r8.4의 4.4 in 그림과 같은 자리)
E1S7_FIG_TOP = 1.80                          # (c) 칸 위에서 (d) 제목 띠 위까지(in)
E1S7_FIG_JITTER = 0.18                       # (d) 왼쪽 칸에서 시드 점을 시드 번호 순으로 가로로 벌리는 반폭


class _Arrow3D(FancyArrowPatch):
    """3차원 두 점을 잇는 화살표 — 그릴 때 축의 투영으로 위치를 정한다."""

    def __init__(self, p, q, **kw):
        super().__init__((0.0, 0.0), (0.0, 0.0), **kw)
        self._v3 = np.array([p, q], float).T

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._v3, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def _at3d(ax3, p):
    """`annotate`의 xycoords — 3차원 점 `p`를 그릴 때 투영한 화면 위치."""
    p = np.asarray(p, float)

    def f(renderer):
        x2, y2, _ = proj3d.proj_transform(*p, ax3.M)
        return Affine2D().translate(*ax3.transData.transform((x2, y2)))
    return f


def _m_view3d(ax3, zoom):
    (x0, x1), (y0, y1), (z0, z1) = E1S6_FIG_LIMITS
    ax3.set_xlim(x0, x1); ax3.set_ylim(y0, y1); ax3.set_zlim(z0, z1)
    ax3.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=zoom)
    ax3.set_proj_type("ortho")
    ax3.view_init(elev=E1S6_FIG_VIEW[0], azim=E1S6_FIG_VIEW[1])
    ax3.set_axis_off()
    ax3.patch.set_alpha(0.0)
    ax3.computed_zorder = False              # 변형 전 모양 → 면 → 화살표 → 글자 순(면끼리는 깊이 정렬)
    for a in (*ax3.collections, *ax3.lines, *ax3.patches, *ax3.texts):
        a.set_clip_on(False)                 # 칸 사이 여백으로 넘쳐도 자르지 않는다
    ax3.set_in_layout(False)                 # 빈 3차원 상자가 저장 여백을 늘리지 않게


def _m_clamp(ax3, g):
    b, h, pad = float(g["b"]), float(g["h"]), 0.03
    ax3.add_collection3d(Poly3DCollection([np.array([[0, -pad, -pad], [0, b + pad, -pad], [0, b + pad, h + pad],
                                                     [0, -pad, h + pad]])],
                                          facecolors=CLAMP, edgecolors=CLAMP_EDGE, linewidths=0.4, alpha=0.9,
                                          zorder=0.5))


def _m_dim3d(ax3, p, q, off, label, xytext, ha="center", va="center", style="<|-|>,head_length=0.5,head_width=0.22"):
    """치수선 — `p`–`q`를 `off`만큼 띄운 양방향 화살표(짧은 치수는 `style`="|-|…")와 보조선, 가운데 글자."""
    p, q, off = (np.asarray(v, float) for v in (p, q, off))
    for e in (p, q):
        ax3.plot(*zip(e + 0.15 * off, e + 1.15 * off), color=INK_MUTED, lw=0.45, zorder=3)
    ax3.add_artist(_Arrow3D(p + off, q + off, arrowstyle=style, mutation_scale=6, color=INK_MUTED, lw=0.6, zorder=3,
                            shrinkA=0, shrinkB=0))
    ax3.annotate(label, xy=(0, 0), xycoords=_at3d(ax3, 0.5 * (p + q) + off), xytext=xytext,
                 textcoords="offset points", fontsize=6.4, color=INK_MUTED, ha=ha, va=va)


def _m_lbracket_geometry(ax3, g, P0, blocks, zoom):
    """치수를 적은 변형 전 L-브래킷 — 회색 면과 렌더 격자선, 고정단, (b)의 첫 팔(주황 선, 글자는 칸 머리), 좌표축."""
    L, b, h, a = (float(g[k]) for k in ("L", "b", "h", "a"))
    F = np.concatenate([_block_faces(x.reshape(*bk[2], 3), frozenset(inner))
                        for x, bk, inner in zip(P0, blocks, L_INNER_FACES)])
    _m_clamp(ax3, g)
    ax3.add_collection3d(Poly3DCollection(F, facecolors=_shaded(F, GEOM_FACE), edgecolors=(0.15, 0.15, 0.15, 0.45),
                                          linewidths=0.15, zorder=2))
    ax3.plot([0.0, L - b], [b / 2, b / 2], [h, h], color=C_EXACT, lw=1.4, zorder=4, solid_capstyle="butt")
    _m_dim3d(ax3, (0, 0, 0), (L - b, 0, 0), (0, -0.11, 0), f"{L - b:.2f}", (0, -5), va="top")
    _m_dim3d(ax3, (L - b, b + a, h), (L, b + a, h), (0, 0.09, 0), f"{b:.2f}", (0, 5), va="bottom")
    _m_dim3d(ax3, (L, b, 0), (L, b + a, 0), (0.09, 0, 0), f"{a:.2f}", (5, 0), ha="left")
    _m_dim3d(ax3, (L, 0, 0), (L, 0, h), (0.09, 0, 0), f"{h:.2f}", (5, 0), ha="left", style="|-|,widthA=0.5,widthB=0.5")
    o = np.array([0.02, 0.62, 0.0])
    for k, lab in enumerate("xyz"):          # 좌표축
        e = np.zeros(3)
        e[k] = 0.11
        ax3.add_artist(_Arrow3D(o, o + e, arrowstyle="-|>,head_length=0.4,head_width=0.2", mutation_scale=7,
                                color=INK_MUTED, lw=0.6, zorder=5, shrinkA=0, shrinkB=0))
        ax3.text(*(o + 1.45 * e), lab, fontsize=6.2, color=INK_MUTED, ha="center", va="center", zorder=6)
    _m_view3d(ax3, zoom)


def _m_lbracket_field(ax3, g, A, blocks, cmap, norm, color, marks, labels, ring, zoom):
    """변형 형상 — 변위 크기 색과 렌더 격자선(칸마다 최대 변위로 정규화, `E1S6_FIG_AMP` 축척), 변형 전 모양은 옅은 회색.
    `marks`의 (점, 변위)마다 운동 방향을 양방향 화살표로 달고(`ring`이면 고리를 더한다) `labels`의 (글자, 어긋남, 정렬)을
    붙인다(글자가 None이면 화살표만)."""
    umax = max(float(np.linalg.norm(x[:, 3:], axis=1).max()) for x in A)
    ghost, faces, vals = [], [], []
    for x, bk, inner in zip(A, blocks, L_INNER_FACES):
        P0 = x[:, :3].reshape(*bk[2], 3)
        U = (x[:, 3:] / umax).reshape(*bk[2], 3)
        fq = _block_faces(np.concatenate([P0 + E1S6_FIG_AMP * U, np.linalg.norm(U, axis=-1)[..., None]], -1),
                          frozenset(inner))
        faces.append(fq[..., :3])
        vals.append(fq[..., 3].mean(1))
        ghost.append(_block_faces(P0, frozenset(inner)))
    Fd, v = np.concatenate(faces), np.concatenate(vals)
    light = np.array(ATLAS_LIGHT) / np.linalg.norm(ATLAS_LIGHT)
    n = np.cross(Fd[:, 2] - Fd[:, 0], Fd[:, 3] - Fd[:, 1])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    fc = np.clip(cmap(norm(v))[:, :3] * (0.80 + 0.20 * np.abs(n @ light))[:, None], 0.0, 1.0)
    _m_clamp(ax3, g)
    ax3.add_collection3d(Poly3DCollection(np.concatenate(ghost), facecolors=(0.80, 0.80, 0.78, 0.30),
                                          edgecolors="none", linewidths=0, zorder=1))
    for p_, q_ in _outline_edges(g):
        ax3.plot(*zip(p_, q_), color=OUTLINE, lw=0.4, zorder=1.5)
    ax3.add_collection3d(Poly3DCollection(Fd, facecolors=fc, edgecolors=(0.1, 0.1, 0.1, 0.30), linewidths=0.15,
                                          zorder=2))
    for (p, u), (label, xytext, ha) in zip(marks, labels):
        q = p + E1S6_FIG_AMP * u             # 변형된 점
        d = 0.5 * E1S6_FIG_ARROW * u / np.linalg.norm(u)
        ar = _Arrow3D(q - d, q + d, arrowstyle="<|-|>,head_length=0.5,head_width=0.25", mutation_scale=7,
                      color=color, lw=1.1, zorder=5, shrinkA=0, shrinkB=0)
        ar.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
        ax3.add_artist(ar)
        if ring:
            ax3.scatter(*q, s=330, facecolor="none", edgecolor=color, linewidth=0.8, zorder=4, depthshade=False)
        if label:
            ax3.annotate(label, xy=(0, 0), xycoords=_at3d(ax3, q), xytext=xytext, textcoords="offset points",
                         fontsize=6.4, color=color, ha=ha, va="center", zorder=7,
                         path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    _m_view3d(ax3, zoom)


def stage6_rows(data_dir: str = DATA_DIR) -> list:
    """`p5_exploit.e1_lbracket_stage6`의 시드별 식별 — (시드, 감사 Λ, 가장 맞는 모드, 그 모드와의 MAC, 지배 성분)."""
    return [(int(r["seed"]), float(r["Lam"]), int(r["best_mode"]), float(r[f"mac_m{r['best_mode']}"]), r["dominant"])
            for r in _read_csv(data_dir, "p5_exploit_e1_lbracket_stage6.csv")]


def _shapes(data_dir, name):
    """그림용 형상 {(출처, 모드): 블록마다 (n, 6) [x y z ux uy uz]} — 드라이버가 쓴 "shape" 파일."""
    shp = {}
    for r in _read_csv(data_dir, name):
        shp.setdefault((r["source"], int(r["mode"])), {}).setdefault(int(r["block"]), []).append(
            [float(r[k_]) for k_ in ("x", "y", "z", "ux", "uy", "uz")])
    return {key: [np.array(v[i]) for i in sorted(v)] for key, v in shp.items()}


def _stage6_shapes(data_dir):
    """FEM 모드 6·8과 단계 6 출력 — `p5_exploit.e1_lbracket_stage6`의 "shape"."""
    return _shapes(data_dir, "p5_exploit_e1_lbracket_stage6_shape.csv")


def _stage7_shapes(data_dir):
    """단계 하나를 더한 실행의 단계 7 출력 {("network", 7): …} — `p5_exploit.e1_lbracket_stage7`의 "shape"."""
    return _shapes(data_dir, "p5_exploit_e1_lbracket_stage7_shape.csv")


def _marks(shapes) -> dict:
    """방향 화살표 — 형상마다 `E1S6_FIG_POINTS`에 가장 가까운 렌더 점과 그 점의 변위(형상의 최대 변위로 나눔)."""
    out = {}
    for key, A in shapes.items():
        X = np.concatenate(A)
        umax = float(np.linalg.norm(X[:, 3:], axis=1).max())
        idx = [int(np.argmin(np.sum((X[:, :3] - np.array(p)) ** 2, axis=1))) for p in E1S6_FIG_POINTS]
        out[key] = [(X[i, :3], X[i, 3:] / umax) for i in idx]
    return out


def stage6_marks(data_dir: str = DATA_DIR) -> dict:
    """그림 1(c)의 방향 화살표(`_marks`)."""
    return _marks(_stage6_shapes(data_dir))


def stage7_marks(data_dir: str = DATA_DIR) -> dict:
    """그림 1(d) 가운데 칸의 방향 화살표(`_marks`) — (c)와 같은 두 점."""
    return _marks(_stage7_shapes(data_dir))


def stage7_rows(data_dir: str = DATA_DIR) -> list:
    """`p5_exploit.e1_lbracket_stage7`의 시드별 행 — 시드, 단계 6·7의 감사 Λ, 하강 1 − Λ₇/Λ₆, 단계 6의 울림, 단계 7의 식별
    ("6" 또는 "mixture")과 FEM 모드 6과의 MAC."""
    return [{"seed": int(r["seed"]), "Lam6": float(r["Lam6"]), "Lam7": float(r["Lam7"]), "drop": float(r["drop"]),
             "flag6": r["flag6"] == "True", "ident7": r["ident7"], "mac7_m6": float(r["mac7_m6"])}
            for r in _read_csv(data_dir, "p5_exploit_e1_lbracket_stage7.csv")]


def _m_added_stage(fig, bb, H, x0s, w3, h3, zoom, g, blocks, cmap, norm, lamref, data_dir):
    """그림 1(d) — 단계 하나를 더한 같은 L-브래킷(E29, `p5_exploit.e1_lbracket_stage7`). 왼쪽: 시드마다 단계 6·7의 감사 Λ(찬 원은
    모드 6, 빈 원은 모드 6·7의 섞임)와 (c) 시드의 순서 검사 문턱 (1 − t)Λ₆; 가운데: 재정렬로 순위 6이 된 그 시드의 단계 7
    출력((c)의 FEM 모드 6 바로 아래); 오른쪽: 여섯 단계(단계 순서)와 일곱 출력 재정렬의 수. 배치는 (c) 칸 위에서 잰 in이다."""
    with open(os.path.join(data_dir, "manifest_p5_exploit_e1_lbracket_stage7.json"), encoding="utf-8") as f:
        man = json.load(f)
    rows, sm, t, s7 = stage7_rows(data_dir), man["summary"], float(man["t"]), int(man["show_seed"])
    n, k = len(rows), [i for i, r in enumerate(rows) if r["seed"] == s7][0]
    l6, l7 = np.array([r["Lam6"] for r in rows]), np.array([r["Lam7"] for r in rows])
    mix = np.array([r["ident7"] != "6" for r in rows])
    n6, nmix = int(np.sum(~mix)), int(np.sum(mix))
    top = bb.y1 - E1S7_FIG_TOP / H
    axd = fig.add_axes([bb.x0, top - 0.42 / H, bb.width, 0.42 / H])
    axd.axis("off")
    _panel(axd, "d")
    heads = (f"Order check: stage 6 is flagged\nif Λ$_7$ < (1 − t) Λ$_6$, t = {t:g}",
             f"Stage 7, seed {s7}, reordered to rank 6\nΛ = {l7[k]:.3f}; MAC {rows[k]['mac7_m6']:.3f} with FEM mode 6",
             f"Modes 1–6 over the {n} seeds")
    for x0, head in zip((x0s[0], x0s[1], 0.655), heads):      # 오른쪽 머리는 표의 왼쪽 끝에 맞춘다
        axd.text(x0, 0.98, head, transform=axd.transAxes, fontsize=6.8, color=INK, ha="left", va="top",
                 linespacing=1.3)
    # 왼쪽 — 단계 6·7의 감사 Λ와 (c) 시드의 문턱
    axl = fig.add_axes([bb.x0 + 0.05 * bb.width, top - 1.50 / H, 0.225 * bb.width, 0.98 / H])
    jit = np.linspace(-E1S7_FIG_JITTER, E1S7_FIG_JITTER, n)     # 시드 번호 순(행은 시드 순)
    for m_ in (6, 7, 8):
        axl.axhline(lamref[m_], color="#9a9893", lw=0.7, ls=":", zorder=1)
        axl.text(1.56, lamref[m_], f"λ$_{m_}$", fontsize=6.4, color=INK_MUTED, va="center", ha="left")
    axl.plot([jit[k], 1 + jit[k]], [l6[k], l7[k]], color=INK_MUTED, lw=0.8, zorder=2)
    axl.scatter(jit, l6, s=11, color=C_FLAG, edgecolor="white", linewidth=0.3, zorder=3)
    axl.scatter(1 + jit[~mix], l7[~mix], s=11, color=INK, edgecolor="white", linewidth=0.3, zorder=3)
    axl.scatter(1 + jit[mix], l7[mix], s=11, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=3)
    thr = (1 - t) * l6[k]
    axl.plot([-0.45, 1.45], [thr, thr], color=C_FLAG, lw=0.8, ls=(0, (3, 2)), zorder=2)
    axl.text(1.45, thr - 0.010, "(1 − t) Λ$_6$", fontsize=6.0, color=C_FLAG, va="top", ha="right")
    n8 = sum(1 for r in stage6_rows(data_dir) if r[2] == E1S6_FIG_TARGET)
    axl.set_xlim(-0.5, 1.5)
    axl.set_ylim(min(lamref[6], float(l7.min())) - 0.045, float(l6.max()) + 0.10)
    axl.set_xticks([0, 1])
    axl.set_xticklabels([f"stage 6\nmode {E1S6_FIG_TARGET}: {n8}", f"stage 7\nmode 6: {n6}\n○ mixture: {nmix}"],
                        fontsize=6.4, linespacing=1.2, va="top")
    axl.set_ylabel("Audit eigenvalue Λ", fontsize=6.8)
    axl.tick_params(labelsize=6.2)
    _m_axes(axl, grid=False)
    # 가운데 — 재정렬로 순위 6이 된 단계 7 출력, (c)의 FEM 모드 6 바로 아래
    key = ("network", 7)
    yc = top - 0.92 / H
    _m_lbracket_field(fig.add_axes([bb.x0 + x0s[1] * bb.width, yc - 0.5 * h3, w3 * bb.width, h3], projection="3d"), g,
                      _stage7_shapes(data_dir)[key], blocks, cmap, norm, INK, stage7_marks(data_dir)[key],
                      (("moves normal to\nthe plate (z)", (-2, 24), "center"), (None, None, None)), False, zoom)
    # 오른쪽 — 여섯 단계(단계 순서) 대 일곱 출력 재정렬
    six, sev = sm["six_stages"], sm["seven_reordered"]
    rows_t = (("stage 6 flagged, seeds", "—", f"{sm['flags_stage6']}"),
              (f"accurate cells (of {6 * n})", f"{six['accurate']}", f"{sev['accurate']}"),
              ("seeds, all six accurate", f"{six['all_accurate_seeds']}", f"{sev['all_accurate_seeds']}"),
              ("inaccurate, not flagged", f"{six['silent']}", f"{sev['silent']}"),
              ("cost, resampled run = 1", "1", f"{sm['cost_ratio']:.2f}"))
    axt = fig.add_axes([bb.x0 + 0.655 * bb.width, top - 1.45 / H, 0.31 * bb.width, 0.95 / H])
    axt.axis("off")
    cx = (0.68, 0.92)
    for c_, lab in zip(cx, ("six\nstages", "seven,\nreordered")):
        axt.text(c_, 1.0, lab, fontsize=6.4, color=INK_MUTED, ha="center", va="top", transform=axt.transAxes,
                 linespacing=1.2)
    axt.plot([0, 1], [0.76, 0.76], color="#cfcfca", lw=0.6, transform=axt.transAxes)
    for i, (lab, a_, b_) in enumerate(rows_t):
        yy = 0.66 - 0.15 * i
        axt.text(0.0, yy, lab, fontsize=6.6, color=INK, ha="left", va="center", transform=axt.transAxes)
        axt.text(cx[0], yy, a_, fontsize=6.6, color=C_FLAG if i < 4 else INK, ha="center", va="center",
                 transform=axt.transAxes)
        axt.text(cx[1], yy, b_, fontsize=6.6, color=INK, ha="center", va="center", transform=axt.transAxes,
                 fontweight="bold" if i < 4 else "normal")


def m_fig_two_failures(data_dir: str = DATA_DIR, outdir: str = FIG_DIR, seed=None, mode: int = E1_FIG_MODE) -> str:
    """L-브래킷에서 순차 신경 고유해석의 두 실패와 그 수리. (a) 초기 구성(가우스 격자족, 250회마다 재추첨,
    식 (2))에서 모드 4의 20 시드 훈련 격자·감사 고유값(λ₄로 나눔)과 재표본 구성의 같은 시드 감사 고유값(마름모); (b) 한 시드의
    모드 4 단계 함수(마지막 훈련 격자의 정확 사영 계수로 고정)의 첫 팔 위 단위 길이당 에너지와 막·굽힘·면외 몫, 마지막 훈련
    격자의 팔 방향 Gauss 절점; (c) 치수를 적은 L-브래킷, 요청한 FEM 모드 6, 균일 표본을 매 반복 다시 뽑은 재표본 구성의 단계 6
    출력(모드 8과의 MAC이 시드 중앙인 시드) — 변위 크기 색과 두 점의 운동 방향; (d) 단계 하나를 더한 같은 구성(`_m_added_stage`)."""
    from matplotlib.ticker import NullFormatter
    with open(os.path.join(data_dir, "manifest_p5_exploit_e1_lbracket.json"), encoding="utf-8") as f:
        man = json.load(f)
    with open(os.path.join(data_dir, "manifest_p5_exploit_e1_lbracket_stage6.json"), encoding="utf-8") as f:
        man6 = json.load(f)
    if seed is None:
        seed = E1_FIG_SEED if E1_FIG_SEED is not None else int(man["profile_seeds"][str(mode)][0])
    seed = int(seed)
    with open(os.path.join(data_dir, "p5_reference_e21_lbracket.json"), encoding="utf-8") as f:
        ref = json.load(f)
    g = ref["geometry"]
    L, b = float(g["L"]), float(g["b"])
    lamref = {int(m["mode"]): float(m["lam_star"]) for m in ref["modes"]}
    chars = {int(m["mode"]): m["character"] for m in ref["modes"]}
    recs = [r for r in _jsonl(data_dir, f"p5_neural_{E1_FIG_TAG}_records.jsonl") if r["mode"] == mode]
    H = E1S6_FIG_H
    fig = plt.figure(figsize=(M_W, H))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.47], hspace=0.44, top=1 - E1S6_FIG_ROWS[0] / H,
                             bottom=1 - E1S6_FIG_ROWS[1] / H)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.26)
    # (a) 20 시드의 훈련 격자 고유값과 감사 고유값
    ax = fig.add_subplot(top[0])
    lr = lamref[mode]
    rs = sorted(recs, key=lambda r: r["Lam"] / r["Lam_train"])
    xs = np.arange(len(rs))
    tr = np.array([r["Lam_train"] / lr for r in rs]); au = np.array([r["Lam"] / lr for r in rs])
    for x_, t_, a_ in zip(xs, tr, au):
        ax.plot([x_, x_], [t_, a_], color="#cfcfca", lw=1.0, zorder=2)
    ax.scatter(xs, tr, s=16, marker="o", facecolor="white", edgecolor=C_EXACT, linewidth=0.9, zorder=3,
               label="training grid")
    ax.scatter(xs, au, s=14, marker="o", color=C_DIAG, edgecolor="white", linewidth=0.3, zorder=3,
               label="audit grid")
    # 재표본 구성((c)·(d)의 실행)의 같은 시드 — 훈련·감사 값의 비가 1.06–1.07이라 로그 축에서 겹치므로 감사 값만 그린다
    rsr = {int(r["seed"]): r for r in _jsonl(data_dir, f"p5_neural_{man6['tag']}_records.jsonl") if r["mode"] == mode}
    ax.scatter(xs, [rsr[int(r["seed"])]["Lam"] / lr for r in rs], s=15, marker="D", color=INK, edgecolor="white",
               linewidth=0.3, zorder=5, label="audit grid, resampled")
    k = [i for i, r in enumerate(rs) if int(r["seed"]) == seed][0]
    ax.plot([k, k], [tr[k], au[k]], color=INK, lw=1.0, zorder=2)
    ax.scatter([k, k], [tr[k], au[k]], s=60, marker="o", facecolor="none", edgecolor=INK, linewidth=0.8, zorder=4,
               label=f"seed {seed}, shown in panel b")
    ax.axhline(1.0, color=INK, lw=0.8, ls="--", zorder=1)
    ax.text(len(rs) - 0.5, 1.6, f"λ$_{mode}$", fontsize=6.6, color=INK, ha="right", va="bottom")   # 마름모 위
    l1 = lamref[1] / lr
    ax.axhline(l1, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(len(rs) - 0.5, l1 * 1.12, "λ$_1$", fontsize=6.6, color=INK_MUTED, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("Seeds, by audit-to-training ratio", fontsize=M_LABEL)
    ax.set_ylabel(f"Eigenvalue / λ$_{mode}$", fontsize=M_LABEL)
    n_below = int(sum(1 for r in recs if r["Lam_train"] < r["Lam_ref"]))
    med = float(np.median([r["Lam"] / r["Lam_train"] for r in recs]))
    med_rs = float(np.median([r["Lam"] / r["Lam_train"] for r in rsr.values()]))
    n_acc, n_rs = (int(sum(1 for r in rr_ if r["outcome"] == "correct")) for rr_ in (recs, rsr.values()))
    _panel(ax, "a")
    head = (f"initial: {n_below} of {len(recs)} training values below λ$_{mode}$,\n"
            f"median audit/training ratio {med:.0f}, {n_acc} of {len(recs)} accurate\n"
            f"resampled: ratio {med_rs:.2f}, {n_rs} of {len(rsr)} accurate")
    ax.legend(fontsize=6.3, frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2, title=head,
              title_fontsize=6.3, alignment="left")
    ax.set_ylim(0.006, 2e5)                  # 범례(세 줄 머리 + 네 항목)가 시드 점 위에 오게
    _m_axes(ax, grid="y")
    ax.yaxis.set_minor_formatter(NullFormatter())
    # (b) 첫 팔의 단위 길이당 에너지
    ax = fig.add_subplot(top[1])
    s, parts, sf, ef = _e1_profile(data_dir, mode, seed)
    ax.plot(s, parts["total"], color="#bdbcb6", lw=2.6, zorder=2, label="total")
    for k_, lab, col, ls in E1_PARTS:
        y = np.where(parts[k_] > 0, parts[k_], np.nan)
        ax.plot(s, y, color=col, lw=0.9, ls=ls, zorder=3, label=lab)
    ax.plot(sf, ef, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=3, label=f"FEM mode {mode}")
    nodes = np.array(man["last_grid_nodes"][f"m{mode}_arm1"], float)
    en = np.interp(nodes, s, parts["total"])
    ax.scatter(nodes, en, s=16, marker="o", facecolor="white", edgecolor=INK, linewidth=0.8, zorder=4,
               label="Gauss nodes, last grid")
    ax.set_yscale("log")
    ylo = max(float(np.nanmin(np.where(parts["in_bending"] > 0, parts["in_bending"], np.nan))) * 0.5,
              float(np.max(parts["total"])) * 1e-7)
    ax.set_ylim(ylo, float(np.max(parts["total"])) * 40.0)
    for xn in nodes:
        ax.axvline(xn, color="#e1e0d9", lw=0.6, zorder=1)
    ax.set_xlim(0.0, L - b)
    ax.set_xlabel("Position x along the first arm", fontsize=M_LABEL)
    ax.set_ylabel("Strain energy per unit\nlength and unit mass", fontsize=M_LABEL)
    _panel(ax, "b")
    ax.legend(fontsize=5.8, frameon=False, loc="upper right", ncol=3, handlelength=1.4, columnspacing=0.5,
              handletextpad=0.5, borderaxespad=0.1)      # 축 안에 들도록(r9.10)
    _m_axes(ax, grid=False)
    ax.yaxis.set_minor_formatter(NullFormatter())
    # (c) 치수를 적은 L-브래킷, 요청한 FEM 모드 6, 재표본 구성의 단계 6 출력
    rows6 = stage6_rows(data_dir)
    s6 = int(man6["show_seed"])
    _, lam6, best6, mac6, _ = [r for r in rows6 if r[0] == s6][0]
    shapes, marks = _stage6_shapes(data_dir), stage6_marks(data_dir)
    from ..drivers import run_p5 as rp
    blocks = rp.render_blocks(g)
    cmap, norm = colormaps[E1S6_FIG_CMAP], Normalize(0.0, 1.0)
    bb = outer[1].get_position(fig)
    axc = fig.add_axes([bb.x0, bb.y1 - 0.42 / H, bb.width, 0.42 / H])   # 제목·머리글 띠(저장 여백이 칸 아래로 늘지 않게)
    axc.axis("off")
    _panel(axc, "c")
    # 3차원 축은 그림 높이만큼만(1.3 in) 잡고 확대로 크기를 맞춘다 — 저장 여백은 축 상자까지 넣기 때문이다
    x0s, w3, zoom = (-0.01, 0.318, 0.646), 0.335, 1.55
    h3, yc = 1.3 / H, bb.y1 - 0.92 / H     # 축 중심은 칸 위에서 0.92 in
    heads = ("L-bracket, clamped at x = 0\norange: first arm, x of panel b",
             f"Requested: FEM mode 6\n{chars[6]}, λ$_6$ = {lamref[6]:.3f}",
             f"Stage 6 output, seed {s6}: Λ = {lam6:.3f}\nMAC {mac6:.3f} with FEM mode {best6} ({chars[best6]}, "
             f"λ$_{best6}$ = {lamref[best6]:.3f})")
    for x0, head in zip(x0s, heads):
        axc.text(x0, 0.98, head, transform=axc.transAxes, fontsize=6.8, color=INK, ha="left", va="top",
                 linespacing=1.3)
    rects = [[bb.x0 + x0 * bb.width, yc - 0.5 * h3, w3 * bb.width, h3] for x0 in x0s]
    _m_lbracket_geometry(fig.add_axes(rects[0], projection="3d"), g, [x[:, :3] for x in shapes[("fem", 6)]], blocks,
                         zoom)
    _m_lbracket_field(fig.add_axes(rects[1], projection="3d"), g, shapes[("fem", 6)], blocks, cmap, norm, INK,
                      marks[("fem", 6)], (("moves normal to\nthe plate (z)", (-2, 24), "center"), (None, None, None)), False, zoom)
    _m_lbracket_field(fig.add_axes(rects[2], projection="3d"), g, shapes[("network", 6)], blocks, cmap, norm, C_FLAG,
                      marks[("network", 6)], (("moves in the\nplate plane (x)", (-8, 28), "center"), ("moves in the\nplate plane (y)", (-6, 26), "center")),
                      True, zoom)
    _m_added_stage(fig, bb, H, x0s, w3, h3, zoom, g, blocks, cmap, norm, lamref, data_dir)
    cax = fig.add_axes([bb.x0 + 0.985 * bb.width, yc - 0.36 / H, 0.009, 0.72 / H])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("|u| / max |u|", fontsize=6.6, color=INK, labelpad=2)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.2, colors=INK_MUTED, length=2, width=0.5)
    cb.outline.set_linewidth(0.4)
    return _save(fig, outdir, "p5m_fig_two_failures.png")


MANUSCRIPT["p5m_fig_two_failures"] = m_fig_two_failures


# 계열 그림(2026-12-17) — 반사 계열 복구의 여유와 계열 병합의 순서. 학습·계산
# 없이 커밋된 기록만 읽는다. (a)(b) E35 단계 6 후보: 표 4의 다섯 조건(첫 통과 = `run_p5_neural.E35_SOURCE`의 단계 6, q·p·m·mq =
# `p5_neural_e35_*`)의 시드별 감사 Λ를 λ6에 대해 — minus만 mode 6에 서고, 기준 없는 선택(감사 Λ가 낮은 계열)의 여유가 원래
# 브래킷 약 20 %, held-out 1–3 %다. (c) held-out L-브래킷 SF-2B(E38)에서 mode 6·7에 선 두 후보의 부호 있는 오차 Δ = Λ − λ와
# 식 (14)의 경계 Δ6 − Δ7 = λ7 − λ6 — 그 위면 감사 Λ 순서가 뒤집힌다(시드 3).
SECTOR_FIG_CONDS = (("first", "Full field", "independent"), ("q", "Full field", "paired"),
                    ("p", "Plus sector", "independent"), ("m", "Minus sector", "independent"),
                    ("mq", "Minus sector", "paired"))
SECTOR_FIG_COLORS = {"Full field": "#8a8984", "Plus sector": C_EXACT, "Minus sector": C_DIAG}


def e35_stage6_candidates(data_dir: str = DATA_DIR) -> dict:
    """형상(lb05 = L-브래킷, lb04 = held-out) → {"lam": 참조 λ*, "conds": 조건 → {시드: 감사 Λ}, "margin": 시드 → (Λ_p − Λ_m)/Λ_m}.
    참조는 E35 채점과 같은 파일(`e35_settings`의 `ref_name`)이다."""
    from ..drivers import p5_stats as st
    from ..drivers import run_p5_neural as run
    out = {}
    for s in run.E35_STRUCTURES:
        ref = run._reference(data_dir, run.e35_settings(s, "m", data_dir=data_dir)["ref_name"])
        recs = st.e35_records(data_dir, s)
        recs["first"] = st.load(data_dir, run.E35_SOURCE[s]["tag"])
        conds = {c: {int(r["seed"]): float(r["Lam"]) for r in recs[c] if int(r["mode"]) == run.E35_STAGE}
                 for c, *_ in SECTOR_FIG_CONDS}
        out[s] = {"lam": {int(k): float(v["lam_star"]) for k, v in ref.items()}, "conds": conds,
                  "margin": {sd: (conds["p"][sd] - conds["m"][sd]) / conds["m"][sd] for sd in sorted(conds["m"])}}
    return out


def e38_merge_order(data_dir: str = DATA_DIR, structure: str = "lb04") -> dict:
    """SF-2B(E38) 한 형상의 시드별 mode 6·7 후보(두 계열의 모든 단계 가운데 `mac_ref` 최댓값 모드가 6·7인 단 하나씩).
    Δ6 = Λ − λ6, Δ7 = Λ − λ7, 간격 λ7 − λ6, 식 (14)를 어긴 시드(Δ6 − Δ7 ≥ 간격 ⇔ Λ6 ≥ Λ7), 상대 감사 여유 |Λ7 − Λ6|/min."""
    from ..drivers import p5_stats as st
    from ..drivers import run_p5_neural as run
    lam = {int(k): float(v["lam_star"]) for k, v in run._reference(data_dir, run.E36_REF[structure]).items()}
    cands = st.e36_cands(data_dir, structure, tag_of=run.e38_tag)
    pick = {}
    for sector, stages in cands.items():
        for k, recs in enumerate(stages, start=1):
            for r in recs:
                mode = int(np.argmax(r["mac_ref"])) + 1
                if mode in (6, 7):
                    key = (int(r["seed"]), mode)
                    if key in pick:
                        raise ValueError(f"시드 {key[0]}에 mode {mode} 후보가 둘이다")
                    pick[key] = (sector, k, float(r["Lam"]))
    seeds = sorted({sd for sd, _ in pick})
    if any((sd, m) not in pick for sd in seeds for m in (6, 7)):
        raise ValueError("mode 6·7 후보가 빠진 시드가 있다")
    d6 = {sd: pick[(sd, 6)][2] - lam[6] for sd in seeds}
    d7 = {sd: pick[(sd, 7)][2] - lam[7] for sd in seeds}
    gap = lam[7] - lam[6]
    l6, l7 = ({sd: pick[(sd, m)][2] for sd in seeds} for m in (6, 7))
    return {"lam": lam, "seeds": seeds, "d6": d6, "d7": d7, "gap": gap,
            "sectors": {sd: pick[(sd, 6)][:2] + pick[(sd, 7)][:2] for sd in seeds},
            "reversed": [sd for sd in seeds if l6[sd] >= l7[sd]],
            "margin": {sd: abs(l7[sd] - l6[sd]) / min(l6[sd], l7[sd]) for sd in seeds}}


def _sector_strips(ax, c, letter, note_xy):
    """(a)(b) 한 형상: 조건마다 시드 20개를 띠로(채운 점 = 독립 표본, 빈 점 = 반사 쌍), plus·minus 독립 표본은 시드끼리 잇는다.
    `note_xy`는 선택 여유 글자의 축 좌표다(형상마다 빈 곳이 다르다)."""
    lam6 = c["lam"][6]
    rng = np.random.default_rng(11)
    jit = {sd: rng.uniform(-0.17, 0.17) for sd in range(64)}
    y = {k: {sd: v / lam6 - 1.0 for sd, v in c["conds"][k].items()} for k, *_ in SECTOR_FIG_CONDS}
    xs = {k: i for i, (k, *_) in enumerate(SECTOR_FIG_CONDS)}
    for sd in sorted(y["m"]):
        ax.plot([xs["p"] + jit[sd], xs["m"] + jit[sd]], [y["p"][sd], y["m"][sd]], color="#d4d3ce", lw=0.5, zorder=1)
    for k, fam, samp in SECTOR_FIG_CONDS:
        col = SECTOR_FIG_COLORS[fam]
        sds = sorted(y[k])
        ax.scatter([xs[k] + jit[sd] for sd in sds], [y[k][sd] for sd in sds], s=13, marker="o",
                   color=col if samp == "independent" else "white", edgecolor=col, linewidth=0.8, zorder=3)
    vals = [v for d in y.values() for v in d.values()]
    lo, hi = min(min(vals), 0.0), max(vals)
    pad = 0.08 * (hi - lo)
    ylim = (lo - pad, hi + pad)
    for k in (6, 7, 8):
        r = c["lam"][k] / lam6 - 1.0
        if ylim[0] <= r <= ylim[1]:
            ax.axhline(r, color=INK if k == 6 else INK_MUTED, lw=0.8, ls="-" if k == 6 else "--", zorder=2)
            ax.text(4.93, r, f"λ$_{k}$", fontsize=M_NOTE, color=INK if k == 6 else INK_MUTED, ha="right", va="bottom")
    m = np.array(list(c["margin"].values()))
    fmt = "{:.1f}" if m.min() >= 0.1 else "{:.2f}"
    ax.text(*note_xy, f"Λ$_+$/Λ$_−$ − 1 =\n{fmt.format(100 * m.min())}–{fmt.format(100 * m.max())}%",
            transform=ax.transAxes, fontsize=M_NOTE, color=INK, ha="left", va="center", linespacing=1.25)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, 4.95)
    ax.set_xticks(range(len(SECTOR_FIG_CONDS)))
    ax.set_xticklabels([f"{fam.split()[0]}\n{'indep.' if samp == 'independent' else 'paired'}"
                        for _, fam, samp in SECTOR_FIG_CONDS], fontsize=6.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%" if abs(v) > 1e-12 else "0"))
    ax.set_ylabel("Audit Λ / λ$_6$ − 1", fontsize=M_LABEL)
    _panel(ax, letter)
    _m_axes(ax, grid="y")


def m_fig_sectors(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """계열 그림 — (a) L-브래킷, (b) held-out L-브래킷의 단계 6 후보(E35), (c) held-out SF-2B 병합 순서(E38)."""
    c = e35_stage6_candidates(data_dir)
    o = e38_merge_order(data_dir)
    fig, axes = plt.subplots(1, 3, figsize=(M_W, 2.85), gridspec_kw={"width_ratios": [1, 1, 1.02]})
    _sector_strips(axes[0], c["lb05"], "a", (0.55, 0.50))
    _sector_strips(axes[1], c["lb04"], "b", (0.03, 0.16))
    ax = axes[2]
    d6, d7, gap = o["d6"], o["d7"], o["gap"]
    xs, ys = np.array(list(d7.values())), np.array(list(d6.values()))
    x0, x1 = xs.min() - 0.35 * np.ptp(xs), xs.max() + 0.25 * np.ptp(xs)
    lim5 = 0.05 * o["lam"][6]
    y0, y1 = 0.0, 1.10 * max(ys.max(), lim5)
    xx = np.array([x0, x1])
    ax.fill_between(xx, xx + gap, y1, color="#f6d5d4", lw=0, zorder=0)
    ax.plot(xx, xx + gap, color=INK, lw=1.0, zorder=2)
    ax.axhline(lim5, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(x1 - 0.01 * (x1 - x0), lim5 + 0.004 * y1, "e$_λ$ = 5% (mode 6)", fontsize=6.2, color=INK_MUTED,
            ha="right", va="bottom")
    ax.text(x0 + 0.03 * (x1 - x0), lim5 - 0.012 * y1, "order reversed", fontsize=6.6, color=C_FLAG, ha="left",
            va="top")
    ax.text(x1 - 0.02 * (x1 - x0), x1 + gap + 0.008 * y1, "Eq. (14): Δ$_6$ − Δ$_7$ = λ$_7$ − λ$_6$", fontsize=6.2,
            color=INK, ha="right", va="bottom")
    for sd in o["seeds"]:
        bad = sd in o["reversed"]
        ax.scatter(d7[sd], d6[sd], s=18 if bad else 13, color=C_FLAG if bad else C_DIAG, edgecolor="white",
                   linewidth=0.4, zorder=4 if bad else 3)
        if bad:
            ax.annotate(f"seed {sd}", (d7[sd], d6[sd]), xytext=(-6, 0), textcoords="offset points", fontsize=6.6,
                        color=C_FLAG, ha="right", va="center")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("Δ$_7$ = Λ − λ$_7$ (plus candidate)", fontsize=M_LABEL)
    ax.set_ylabel("Δ$_6$ = Λ − λ$_6$ (minus candidate)", fontsize=M_LABEL)
    _panel(ax, "c")
    _m_axes(ax, grid="both")
    fig.tight_layout(w_pad=0.8)
    return _save(fig, outdir, "p5m_fig_sectors.png")


MANUSCRIPT["p5m_fig_sectors"] = m_fig_sectors
