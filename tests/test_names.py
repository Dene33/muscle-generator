import pytest

from musclegen.leg import label
from musclegen.names import record_for
from musclegen.sides import LEFT_BODY, LEFT_MUSCLE, base_name


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("R_AM", "AM"),
        ("AM_r", "AM"),
        ("m_sartorius_R(2)_tendon", "sartorius"),
        ("t_left_SM_1", "SM_1"),
        ("EDL_TENDONII_r", "EDL_TENDONII"),
        ("glmax1_r", "glmax1"),
    ],
)
def test_base_name(name, base):
    assert base_name(name) == base


def test_left_rules():
    assert LEFT_BODY.search("femur_l") and LEFT_BODY.search("LFemur") and LEFT_BODY.search("left_tibia")
    assert not LEFT_BODY.search("femur_r") and not LEFT_BODY.search("pelvis")
    assert LEFT_MUSCLE.search("glmax_l") and LEFT_MUSCLE.search("L_AM") and not LEFT_MUSCLE.search("glmax_r")


@pytest.mark.parametrize(
    ("family", "name", "record", "confidence"),
    [
        ("mammal", "glmax1_r", "gluteus-maximus", "high"),
        ("mammal", "SAR_r", "puboischiofemoralis-internus", "medium"),
        ("mammal", "vasint_r", "femorotibialis", "high"),
        ("archosaur", "IF_a", "iliofibularis", "high"),
        ("archosaur", "FTIM_m", "femorotibialis", "high"),
        ("archosaur", "TC", "tibialis-anterior", "medium"),
        ("alligator2025", "TC", "extensor-digitorum-longus-hl", "medium"),
        ("alligator2025", "EDL", "tibialis-anterior", "medium"),
        ("alligator2025", "PP", "interosseus-cruris", "medium"),
        ("alligator2025", "FC", "pronator-profundus-pes", "medium"),
        ("frog", "SA_r", "pubotibialis", "high"),
        ("frog", "LD_r", None, "none"),
        ("functional", "hip_extensor", None, "none"),
        ("mammal", "zzz", None, "none"),
    ],
)
def test_record_for(family, name, record, confidence):
    assert record_for(family, name)[:2] == (record, confidence)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("tibiotarsus_r", "shank"),
        ("hallux_r", "toes"),
        ("tarsometatarsus", "foot"),
        ("patella_r", "patella"),
        ("upper_leg_R", "femur"),
        ("lower_leg", "shank"),
        ("pelvis", "pelvis"),
        ("head", "other"),
    ],
)
def test_bone_labels(body, expected):
    assert label(body) == expected
