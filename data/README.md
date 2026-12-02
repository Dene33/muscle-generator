# Leg data (version 0, 2 December 2026)

Every file here comes from someone else. Treat it as untrusted and run Python on it with `-I`.

| Folder | Content |
|---|---|
| `raw/` | Files as downloaded or cloned, one folder per source |
| `extracted/` | Archives unpacked by `scripts/extract.py` (zip) and `scripts/extract_rar.py` (rar, via the system libarchive). `frog_model/` is a patched copy of the frog model: one attribute that current MuJoCo rejects was removed |
| `legs/` | **The dataset**: one folder per species, made by `../analysis/build_dataset.py`, checked by `../analysis/check_dataset.py` |
| `volumes/` | Muscle shapes as OBJ: `human/` (BodyParts3D), `rat/`, `australopithecus/` (Lucy); made by `../analysis/convert_volumes.py`. Not yet matched to the legs |
| `legs_v0.json` | Older flat list from `../analysis/attachments.py` |

## `legs/<id>/leg.json`

One right hind leg per species, in metres, in the source model's own world frame, posed at the model's default joint values.

- `species`, `group` (primates, other mammals, frogs, birds, crocodiles, extinct), `living`, `reconstruction` (extinct species: muscles inferred, not dissected), `functional_groups` (horse and emu: muscles are lumped by action, not anatomical), `licence`, `source`, `note`.
- `bones`: `name`, `label` (pelvis, femur, patella, shank, foot, toes, other; "pelvis" also covers the trunk and tail pieces that muscles attach to), `parent`, `mesh` (`bones/<name>.ply`, world coordinates), `frame` (4×4, body to world).
- `joints`: `name`, `parent`, `child`, `type`, `origin` (world), `dofs`: `coordinate`, `rotation` (true/false), `axis` (joint frame), `axis_world`, `range` (radians or metres), `default`, `locked`.
- `muscles`: `name` (as in the source), `record` (one of the 42 homology groups in `raw/git/comparative`, or null), `record_confidence` (high, medium, none), `record_note`, `path` (points: `bone`, `local`, `world`, `conditional` for via points active only in part of the joint range), `origin_off` and `insertion_off` (distance of the end from its bone's surface, as a share of that bone's size), `max_force` (N), `optimal_fiber_length`, `tendon_slack_length` (m), `pennation`, `wraps` (names of wrapping surfaces; the surfaces themselves are not copied yet).

`legs/index.json` lists the legs; `legs/summary.json` has the check results; `legs/gallery.png` draws them all.

## Sources and licences

| Leg | Source | Licence shown |
|---|---|---|
| human | MS-Human-700, https://github.com/LNSGroup/MS-Human-700 | Apache 2.0 |
| bonobo, chimpanzee, gorilla, orangutan, gibbon, siamang, macaque | https://zenodo.org/records/20041122 | CC BY 4.0 |
| australopithecus | https://doi.org/10.17863/CAM.96503 (model), https://doi.org/10.6084/m9.figshare.23266566 (volumes) | not read; CC BY 4.0 |
| dog | https://github.com/vittorione94/MusculoskeletalDog | MIT |
| cat | https://simtk.org/projects/cat-hindlimb | none shown |
| sheep | https://simtk.org/projects/sheep_hind_limb | CC BY-NC (SimTK label) |
| horse | https://simtk.org/projects/shadowfax | see SimTK |
| mouse | https://simtk.org/projects/mousehindlimb | MIT use agreement (SimTK) |
| rat | https://simtk.org/projects/rat_hlimb_model | custom on SimTK, CC BY 3.0 on the OpenSim wiki |
| kangaroo rat | https://zenodo.org/records/5002592 | CC0 |
| frog | https://github.com/frogtronics/mujoco150_KM | none shown |
| ostrich | https://zenodo.org/records/4953932 | CC0 |
| emu | https://simtk.org/projects/emily_project | CC BY-NC (SimTK label) |
| tinamou | supplement S6 of https://doi.org/10.1371/journal.pcbi.1008843 | CC BY (article) |
| guinea fowl | https://simtk.org/projects/guineafowl | CC BY 4.0 (SimTK label) |
| alligator | https://doi.org/10.6084/m9.figshare.28485011 | CC BY 4.0 |
| chicken, pheasant, crocodile, Allosaurus, Archaeopteryx, Dilophosaurus, Lesothosaurus, Microraptor, Plateosaurus, Tyrannosaurus, Velociraptor | https://doi.org/10.6084/m9.figshare.12776084 | CC BY 4.0 |
| Gracilisuchus, Riojasuchus, Marasuchus | figshare 28695902, 25921495, 25955887 | CC BY 4.0 |
| Coelophysis | https://zenodo.org/records/4012230 | CC0 |
| human volumes | BodyParts3D, https://dbarchive.biosciencedbc.jp/en/bodyparts3d/ | CC BY 4.0, attribution: "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International" |
| rat volumes | https://doi.org/10.6084/m9.figshare.19228611 | CC BY 4.0 |

Also downloaded, not used in `legs/`: duplicate dinosaur SIMM files (`trex/`, `velociraptor/`), chimpanzee bones of a GaitSym model (`quadruped_sellers/`), turtle and carnivoran tables, frog movies, MyoSim and ostrichRL (`raw/git/`).

## Known faults

- Lesothosaurus and Velociraptor toes, and the guinea fowl patella, are 8-point placeholder boxes; Australopithecus foot and toes and one Tyrannosaurus toe have no mesh. Ends on these cannot be checked.
- The big tail muscle (caudofemoralis longus) of reptiles and dinosaurs starts on tail bones that are not drawn, so its origin is "off the bone".
- The rat has 10 ends further than 5% from their bone; the guinea fowl 16.
- Alligator, crocodile and bird papers use the labels TA, TC and EDL for different muscles. The map follows each paper's own table; these are marked `medium`.
- A model that lacks a muscle is not proof that the animal lacks it: the seven ape and monkey models leave out the obturators, gemelli and quadratus femoris, which these animals have.
- Joint axes of OpenSim CustomJoints are read as successive (body-fixed) rotations. Default poses differ between models (the rat is crouched, the frog stretched).
- None of the BodyParts3D muscle meshes is closed (watertight); they need repair before volume measurements.
