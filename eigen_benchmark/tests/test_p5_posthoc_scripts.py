"""E35–E39의 사후 분석 스크립트(`docs/paper4-p5/posthoc`) — 기록만 읽는 것은 커밋된 출력을 그대로 다시 낸다."""
import os
import subprocess
import sys

import pytest

HERE = os.path.join("docs", "paper4-p5", "posthoc")
FROM_RECORDS = ("e35_e37_posthoc", "e38_cells", "e38_posthoc", "e39_last_decay", "e39_late_fluct", "e39_prop_posthoc", "e39_tables")
FROM_NETWORKS = ("e38_aux_R", "e38_aux_S", "e38_b", "e38_b_seeds", "e38_phase0_equiv", "e38_prep_diag")


@pytest.mark.parametrize("name", FROM_RECORDS)
def test_the_committed_output_is_reproduced_from_the_records(name):
    r = subprocess.run([sys.executable, os.path.join(HERE, f"{name}.py")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stderr[-800:]
    with open(os.path.join(HERE, f"{name}.txt"), encoding="utf-8") as f:
        assert r.stdout == f.read()


def test_every_script_has_its_output():
    scripts = {f[:-3] for f in os.listdir(HERE) if f.endswith(".py")}
    outputs = {f[:-4] for f in os.listdir(HERE) if f.endswith(".txt")}
    assert outputs == set(FROM_RECORDS) | set(FROM_NETWORKS)
    assert scripts == {n for n in outputs if not n.startswith("e38_aux")} | {"e38_aux"}
