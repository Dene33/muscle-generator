import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ALLEN = "extracted/archosaurs13/Allen_OpenSim/Allen et al 2021 OpenSim/"
ALLEN_URL = "https://doi.org/10.6084/m9.figshare.12776084"
PRIMATES = "extracted/primates/Primate_models/Primate_models/"
PRIMATE_URL = "https://zenodo.org/records/20041122"
RIGHT_TENDON = r"(_r|_R|_R\d|_R\(\d\))(_tendon)?$"


@dataclass(frozen=True)
class Source:
    id: str
    reader: str
    path: str
    species: str
    group: str
    living: bool
    family: str
    licence: str
    url: str
    note: str = ""
    tendon_side: str = RIGHT_TENDON
    mirror: bool = False
    femur_hint: str | None = None
    drop_left_prefixed: bool = False

    @property
    def reconstruction(self) -> bool:
        return "reconstruction" in self.note


def primate(id_: str, folder: str, file: str, species: str) -> Source:
    return Source(
        id_, "opensim", PRIMATES + f"{folder}/{file}", species, "primates", True, "mammal", "CC-BY-4.0", PRIMATE_URL
    )


def allen(id_: str, file: str, species: str, group: str = "extinct", living: bool = False) -> Source:
    note = "" if living else "reconstruction"
    return Source(id_, "opensim", ALLEN + file, species, group, living, "archosaur", "CC-BY-4.0", ALLEN_URL, note)


SOURCES = [
    Source(
        "human",
        "mujoco",
        "raw/git/MS-Human-700/MS-Human-700.xml",
        "Homo sapiens",
        "primates",
        True,
        "mammal",
        "Apache-2.0",
        "https://github.com/LNSGroup/MS-Human-700",
    ),
    primate("bonobo", "Bonobo", "bonobo_model.osim", "Pan paniscus"),
    primate("chimpanzee", "Chimpanzee", "chimpanzee_model.osim", "Pan troglodytes"),
    primate("gorilla", "gorilla", "Gorilla_model.osim", "Gorilla gorilla"),
    primate("orangutan", "Orangutan", "Orangutan_model.osim", "Pongo sp."),
    primate("gibbon", "gibbon", "Gibbon_model.osim", "Hylobatidae"),
    primate("siamang", "Siamang", "Siamang_model.osim", "Symphalangus syndactylus"),
    primate("macaque", "Macaque", "Macaque_model.osim", "Macaca sp."),
    Source(
        "australopithecus",
        "opensim",
        "extracted/australopithecus/Wiseman_dataset/Wiseman_dataset/Wiseman_afarensis_staticModel.osim",
        "Australopithecus afarensis",
        "primates",
        False,
        "mammal",
        "see record",
        "https://doi.org/10.17863/CAM.96503",
        "reconstruction",
    ),
    Source(
        "dog",
        "mujoco",
        "raw/git/MusculoskeletalDog/musculoskeletal_dog/models/dog_muscles_Millard.xml",
        "Canis familiaris",
        "other mammals",
        True,
        "mammal",
        "MIT",
        "https://github.com/vittorione94/MusculoskeletalDog",
        "forces scaled, not measured",
    ),
    Source(
        "cat",
        "opensim",
        "extracted/cat/Cat Hindlimb/Cat_hindlimb/cat_hindlimb.osim",
        "Felis catus",
        "other mammals",
        True,
        "mammal",
        "none shown",
        "https://simtk.org/projects/cat-hindlimb",
    ),
    Source(
        "sheep",
        "opensim",
        "extracted/sheep/Sheep Hind Limb Model Lerner et al/Sheep_Hind_Limb_Model_Package_Lerner_et_al/Sheep_Hind_Limb_Model_Lerner_et_al.osim",
        "Ovis aries",
        "other mammals",
        True,
        "mammal",
        "CC-BY-NC (SimTK label)",
        "https://simtk.org/projects/sheep_hind_limb",
    ),
    Source(
        "horse",
        "opensim",
        "extracted/horse/Horse ICB/Models and model data/Equus_ferus_caballus_19D50M_ICB_v1.osim",
        "Equus caballus",
        "other mammals",
        True,
        "functional",
        "see SimTK",
        "https://simtk.org/projects/shadowfax",
        "functional muscle groups",
        femur_hint=r"hind|pelvic|femur",
    ),
    Source(
        "mouse",
        "opensim",
        "extracted/mouse/Mouse_hindlimb_2024/Mouse_hindlimb_2024.osim",
        "Mus musculus",
        "other mammals",
        True,
        "mammal",
        "MIT use agreement (SimTK)",
        "https://simtk.org/projects/mousehindlimb",
    ),
    Source(
        "rat",
        "opensim",
        "extracted/rat/rat_hindlimb_0.2/rat_hindlimb_0.2.osim",
        "Rattus norvegicus",
        "other mammals",
        True,
        "mammal",
        "custom / CC-BY-3.0",
        "https://simtk.org/projects/rat_hlimb_model",
    ),
    Source(
        "kangaroo_rat",
        "simm",
        "extracted/kangaroo_rat/KratModel",
        "Dipodomys sp.",
        "other mammals",
        True,
        "mammal",
        "CC0",
        "https://zenodo.org/records/5002592",
    ),
    Source(
        "frog",
        "mujoco",
        "extracted/frog_model/Kassina.xml",
        "Phlyctimantis maculatus",
        "frogs",
        True,
        "frog",
        "none shown",
        "https://github.com/frogtronics/mujoco150_KM",
        "left leg mirrored to the right; legacy MuJoCo 1.50 file patched (option/collision removed)",
        tendon_side=r"^t_left_",
        mirror=True,
    ),
    Source(
        "ostrich",
        "opensim",
        "extracted/ostrich_hutchinson/Models_and_Motion/Ostrich_Run_Rigid_Tendon.osim",
        "Struthio camelus",
        "birds",
        True,
        "archosaur",
        "CC0",
        "https://zenodo.org/records/4953932",
    ),
    Source(
        "emu",
        "opensim",
        "extracted/emu/Models and code/Models and code/Models/Dromaius_model_v4_intermed.osim",
        "Dromaius novaehollandiae",
        "birds",
        True,
        "functional",
        "CC-BY-NC (SimTK label)",
        "https://simtk.org/projects/emily_project",
        "functional muscle groups",
    ),
    Source(
        "tinamou",
        "opensim",
        "extracted/tinamou/S1_model/DDT09_Tinamou_Model.osim",
        "Eudromia elegans",
        "birds",
        True,
        "archosaur",
        "CC-BY (article)",
        "https://doi.org/10.1371/journal.pcbi.1008843",
        drop_left_prefixed=True,
    ),
    Source(
        "guinea_fowl",
        "opensim",
        "extracted/guinea_fowl/GuineaFowl2020a/GuineaFowl2020a/GuineaFowl2019V2_4.0.osim",
        "Numida meleagris",
        "birds",
        True,
        "archosaur",
        "CC-BY-4.0 (SimTK label)",
        "https://simtk.org/projects/guineafowl",
    ),
    allen("chicken", "Gallus/Gallus_J3 jrh.osim", "Gallus gallus", "birds", True),
    allen("pheasant", "Phasianus/Phasianus_J2_JRH.osim", "Phasianus colchicus", "birds", True),
    Source(
        "alligator",
        "opensim",
        "extracted/alligator/osim_analysis/osim_analysis_ver3/osim/Alligator_hind_al05_scaled.osim",
        "Alligator mississippiensis",
        "crocodiles",
        True,
        "alligator2025",
        "CC-BY-4.0",
        "https://doi.org/10.6084/m9.figshare.28485011",
    ),
    allen("crocodile", "Crocodylus/Croc_J2 - initial wrapJRHnew.osim", "Crocodylus niloticus", "crocodiles", True),
    Source(
        "gracilisuchus",
        "opensim",
        "extracted/gracilisuchus/Gracilisuchus/Gracilisuchus_FINAL_April2025.osim",
        "Gracilisuchus stipanicicorum",
        "extinct",
        False,
        "archosaur",
        "CC-BY-4.0",
        "https://doi.org/10.6084/m9.figshare.28695902",
        "reconstruction",
    ),
    Source(
        "riojasuchus",
        "opensim",
        "extracted/riojasuchus/Riojasuchus/Riojasuchus_2024_FINALJAnat.osim",
        "Riojasuchus tenuisceps",
        "extinct",
        False,
        "archosaur",
        "CC-BY-4.0",
        "https://doi.org/10.6084/m9.figshare.25921495",
        "reconstruction",
    ),
    Source(
        "marasuchus",
        "opensim",
        "extracted/lagosuchus/Marasuchus_2024v4model/Marasuchus_2024v4.osim",
        "Marasuchus lilloensis",
        "extinct",
        False,
        "archosaur",
        "CC-BY-4.0",
        "https://doi.org/10.6084/m9.figshare.25955887",
        "reconstruction",
    ),
    Source(
        "coelophysis",
        "opensim",
        "extracted/coelophysis/OpenSim_Model_Files/Coelophysis_variant_1.osim",
        "Coelophysis bauri",
        "extinct",
        False,
        "archosaur",
        "CC0",
        "https://zenodo.org/records/4012230",
        "reconstruction",
    ),
    allen("allosaurus", "Allosaurus/allo_J36_Rleg2.osim", "Allosaurus"),
    allen("archaeopteryx", "Archaeopteryx/Archo_J5 initial wrapJRHnew.osim", "Archaeopteryx"),
    allen("dilophosaurus", "Dilophosaurus/dilo_J21-JRHnew.osim", "Dilophosaurus"),
    allen("lesothosaurus", "Lesothosaurus/Lesotho_J3_jrh.osim", "Lesothosaurus"),
    allen("microraptor", "Microraptor/Micro_J8_JRH.osim", "Microraptor"),
    allen("plateosaurus", "Plateosaurus/Plateo_J3_JRH.osim", "Plateosaurus"),
    allen("tyrannosaurus", "Tyrannosaurus/trex J42-1legJRH2020.osim", "Tyrannosaurus"),
    allen("velociraptor", "Velociraptor/veloc_J13jrh.osim", "Velociraptor"),
]

CLADE = {
    "primates": "mammals",
    "other mammals": "mammals",
    "birds": "archosaurs",
    "crocodiles": "archosaurs",
    "extinct": "archosaurs",
    "frogs": "amphibians",
}
BY_ID = {s.id: s for s in SOURCES}


def git_head(repo: Path) -> str | None:
    head = repo / ".git" / "HEAD"
    if not head.exists():
        return None
    ref = head.read_text().strip()
    if not ref.startswith("ref: "):
        return ref
    name = ref[5:]
    loose = repo / ".git" / name
    if loose.exists():
        return loose.read_text().strip()
    packed = repo / ".git" / "packed-refs"
    for line in packed.read_text().splitlines() if packed.exists() else []:
        if line.endswith(" " + name):
            return line.split()[0]
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(raw: Path) -> dict:
    files = {
        str(p.relative_to(raw)): dict(bytes=p.stat().st_size, sha256=sha256(p))
        for p in sorted(raw.rglob("*"))
        if p.is_file() and p.relative_to(raw).parts[0] != "git"
    }
    repos = {p.name: git_head(p) for p in sorted((raw / "git").iterdir()) if p.is_dir()}
    return dict(files=files, git=repos)


def verify(raw: Path, recorded: Path) -> list[str]:
    expected, actual = json.loads(recorded.read_text()), manifest(raw)
    problems = []
    for kind in ("files", "git"):
        for key in sorted(set(expected[kind]) | set(actual[kind])):
            if expected[kind].get(key) != actual[kind].get(key):
                problems.append(f"{kind}: {key}")
    return problems
