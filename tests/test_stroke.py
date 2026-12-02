import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from musclegen import stroke

ARM = """<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="upper">
      <site name="a" pos="0.1 0 0"/>
      <body name="lower" pos="0 -0.3 0">
        <joint name="elbow_r" type="hinge" axis="0 0 1" range="0 1.5" limited="true"/>
        <joint name="follower_r" type="hinge" axis="1 0 0" range="-1 1" limited="true"/>
        <geom type="capsule" size="0.01 0.1" pos="0 -0.1 0"/>
        <site name="b" pos="0.1 -0.1 0"/>
        <site name="c" pos="-0.1 -0.1 0"/>
      </body>
    </body>
  </worldbody>
  <equality><joint joint1="follower_r" joint2="elbow_r" polycoef="0 0.5 0 0 0"/></equality>
  <tendon>
    <spatial name="front_r"><site site="a"/><site site="b"/></spatial>
    <spatial name="back_r"><site site="a"/><site site="c"/></spatial>
  </tendon>
  <actuator>
    <general tendon="front_r" gainprm="0 0 1000"/>
    <general tendon="back_r" gainprm="0 0 1000"/>
  </actuator>
</mujoco>
"""


@pytest.fixture
def arm(tmp_path):
    (tmp_path / "arm.xml").write_text(ARM)
    return stroke.Body("arm", "arm.xml", r"_r$")


def tendon_length(site: tuple, elbow: float) -> float:
    turn = Rotation.from_rotvec([0, 0, elbow]) * Rotation.from_rotvec([0.5 * elbow, 0, 0])
    return float(np.linalg.norm(np.array([0, -0.3, 0]) + turn.apply(site) - np.array([0.1, 0, 0])))


FRONT, BACK = (0.1, -0.1, 0), (-0.1, -0.1, 0)


def test_lengths_follow_hinge_and_coupling(arm, tmp_path):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(tmp_path / "arm.xml"))
    lengths = stroke.Lengths(m)
    q = m.qpos0.copy()
    q[0] = 0.8
    np.testing.assert_allclose(lengths(q), [tendon_length(FRONT, 0.8), tendon_length(BACK, 0.8)])
    assert lengths.d.qpos[1] == pytest.approx(0.4)


def test_analyse_reports_stroke_force_and_crowding(arm, tmp_path):
    out = stroke.analyse(arm, tmp_path, np.random.default_rng(0), [0.3e6, 1e12], samples=200)
    assert out["joints"] == 1 and out["muscles"] == 2
    sweep = np.array([[tendon_length(s, a) for s in (FRONT, BACK)] for a in np.linspace(0, 1.5, 13)])
    strokes = (sweep.max(0) - sweep.min(0)) / sweep.max(0)
    np.testing.assert_allclose(out["stroke_one_joint"], np.percentile(strokes, [10, 50, 90]))
    assert out["force_n"] == [1000, 1000, 1000]
    thick, thin = out["by_stress"]["300000.0"], out["by_stress"]["1000000000000.0"]
    assert thick["diameter_mm"][1] == pytest.approx(2 * math.sqrt(1000 / 0.3e6 / math.pi) * 1000)
    assert thick["overlapping_pairs"] == 1 and thin["overlapping_pairs"] == 0 and thick["pairs"] == 1


def test_crowding_counts_pairs():
    line = np.array([[0, 0, 0], [1, 0, 0.0]])
    hits, degree = stroke.crowding(
        [line, line + np.array([0, 0.1, 0]), line + np.array([0, 5, 0])], np.array([0.1, 0.1, np.nan])
    )
    assert hits == 1 and degree.tolist() == [1, 1, 0]


def test_summary_uses_the_lowest_stress(arm, tmp_path):
    result = stroke.run([arm], tmp_path, [1e12, 0.3e6], samples=50)
    assert stroke.summary(result)["arm"]["overlapping_pairs"] == 1


def test_run_is_seeded(arm, tmp_path):
    a = stroke.run([arm], tmp_path, [0.3e6], seed=3, samples=50)
    b = stroke.run([arm], tmp_path, [0.3e6], seed=3, samples=50)
    assert a == b
