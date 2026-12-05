# Muscle generator: resources

Collected 30 Nov to 1 Dec 2026. The pipeline in `plan.md` uses what is marked as downloaded.

**How checked:** [I] I opened the files. [V] read on the source page. [S] seen only in a search summary. [X] could not be opened.
**Licence:** OK = commercial use allowed as stated. SA = allowed, share-alike or copyleft. RES = research or non-commercial only. ? = unclear, missing or conflicting. Not legal advice. Labels come from pages and repository headers; most licence texts behind SimTK links were not opened.

## 1. Muscle layouts with attachment points

| Body | Muscles | Hind limb or leg? | Format | Licence | Check | Link |
|---|---|---|---|---|---|---|
| Dog, whole body | 127, all with both ends attached to bones; 133 wrap references; 35 joints with ranges; 172 mesh files | yes | MuJoCo | OK, MIT | [I] | https://github.com/vittorione94/MusculoskeletalDog |
| Ostrich, legs and neck | 68 leg + 52 neck tendons; 44 bone meshes | yes | MuJoCo | OK, MIT | [I] | https://github.com/vittorione94/ostrichrl |
| Human MyoSim: legs 80, full body 416 | leg paths 2 to 8 points, with wraps | yes | MuJoCo | ? Apache 2.0; two papers say the MoBL-ARMS arm part is non-commercial | [I] | https://github.com/MyoHub/myo_sim |
| Human MS-Human-700 | 700 (50 per leg) | yes | MuJoCo | OK, Apache 2.0 | [I] | https://github.com/LNSGroup/MS-Human-700 |
| Human Rajagopal full body | 80 lower limb; the same leg as MS-Human-700's (39 shared muscles, same bones and points, five knee muscles up to 11 mm apart) | yes | OpenSim | OK, "MIT Use Agreement" | [I] | https://simtk.org/projects/full_body |
| Human gait2392 and other OpenSim core models | 92 and fewer | yes | OpenSim | OK, CC BY 3.0 label | [V] | https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53090607/Musculoskeletal+Models |
| Horse, gait simulation | count not stated | yes | OpenSim, Hyfydy, CSV | OK, "MIT Use Agreement" | [V] | https://simtk.org/frs/?group_id=2821 |
| Mouse hind limb | 39 or 44 (page gives both) | yes | OpenSim | OK, "MIT Use Agreement" | [V] | https://simtk.org/projects/mousehindlimb |
| Chimpanzee hind limb | not stated | yes | OpenSim | ? MIT on the wiki, none on its own page | [V] | https://simtk.org/projects/chimphindlimb |
| Rat hind limb | 38 | yes | OpenSim | ? "Custom" on SimTK, CC BY 3.0 on the wiki | [V] | https://simtk.org/projects/rat_hlimb_model |
| Guinea fowl hind limb | not stated; architecture tables | yes | OpenSim | OK, CC BY 4.0 label | [V] | https://simtk.org/frs/?group_id=1672 |
| Emu | not listed; model and 3D bones in zip | yes | OpenSim | RES, "Creative Commons ANC 4.0" label | [V] | https://simtk.org/projects/emily_project |
| Ostrich (Hutchinson) | 36 groups | yes | OpenSim | ? custom agreement | [V] | https://simtk.org/projects/ostrich_model/ |
| Ostrich simulation | not stated | yes | OpenSim | RES, "Creative Commons ANC" label | [V] | https://simtk.org/projects/ostrichopensim |
| Horse forelimb | not stated | no | geometry | ? none shown | [V] | https://simtk.org/projects/horse/ |
| Cat hind limb | 25 | yes | paper | ? | [S] | https://simtk.org/docman/view.php/1811/12105/ |
| Fruit fly leg | yes | insect | OpenSim, MuJoCo | ? no link found | [V] | https://arxiv.org/html/2509.06426 |
| TLEM 2.0 human leg | attachments, lines, wrapping, bones | yes | dataset | RES | [S] | https://research.utwente.nl/en/publications/tlem-20-a-comprehensive-musculoskeletal-geometry-dataset-for-subj |
| AnyBody AMMR | many | yes | AnyBody | RES, needs AnyBody licence | [V] | https://github.com/AnyBody/ammr |
| DiffNeuSim bodies | 290 to 416, human | yes | own | RES for bodies (code Apache 2.0) | [V] | https://github.com/neumovelab/diffneusim |
| Mouse forelimb (MausSpaun) | 50 | no | MuJoCo | [X] 404 | [X] | https://github.com/AdaptiveMotorControlLab/MausSpaun |

**Dataset version 0 (2 December 2026):** 37 species, one right hind leg each, in one format (schema: `src/musclegen/leg.py`; sources and licences: `src/musclegen/sources.py`; picture: `data/legs/gallery.png`).

| Group | Species | Muscles per leg |
|---|---|---|
| Primates (9) | human; bonobo, chimpanzee, gorilla, orangutan, gibbon, siamang, macaque; Australopithecus (extinct) | 50; 36 each; 38 |
| Other mammals (7) | dog, cat, sheep, mouse, rat, kangaroo rat; horse (muscles lumped by action) | 20 to 42; horse 12 |
| Frog (1) | Phlyctimantis (Kassina) maculatus | 28 |
| Birds (6) | ostrich, tinamou, guinea fowl, chicken, pheasant; emu (lumped by action) | 34 to 57; emu 9 |
| Crocodiles (2) | alligator, Nile crocodile | 36, 37 |
| Extinct reptiles and dinosaurs (12) | Allosaurus, Archaeopteryx, Coelophysis, Dilophosaurus, Gracilisuchus, Lesothosaurus, Marasuchus, Microraptor, Plateosaurus, Riojasuchus, Tyrannosaurus, Velociraptor | 33 to 38 |

37 species: 24 living, 13 extinct; 35 with anatomical muscles. 1279 muscles, 1254 given a homology group. Of 2558 muscle ends, 2451 (96%) lie within 5% of their bone's size from the bone, 68 further, 39 on bones without a real mesh (`metrics/build.json`; per leg in `data/legs/summary.json`).

Muscle shapes (volumes): human, 41 muscles and 12 bones (BodyParts3D, CC BY 4.0); rat, about 35 muscles (CC BY 4.0); Lucy, about 45 reconstructed muscles (CC BY 4.0). In `data/volumes/`, not yet matched to the legs.

**Known data faults**

- Lesothosaurus and Velociraptor toes, and the guinea fowl patella, are 8-point placeholder boxes; Australopithecus foot and toes and one Tyrannosaurus toe have no mesh. Ends on these cannot be checked.
- The big tail muscle (caudofemoralis longus) of reptiles and dinosaurs starts on tail bones that are not drawn, so its origin is "off the bone".
- The rat has 10 ends further than 5% from their bone; the guinea fowl 16.
- Alligator, crocodile and bird papers use the labels TA, TC and EDL for different muscles. The map follows each paper's own table; these are marked `medium`.
- A model that lacks a muscle is not proof that the animal lacks it: the seven ape and monkey models leave out the obturators, gemelli and quadratus femoris, which these animals have.
- Joint axes of OpenSim CustomJoints are read as successive (body-fixed) rotations. Default poses differ between models (the rat is crouched, the frog stretched).
- Three models ship two mesh sets under the same file names (horse full and low-poly; Gracilisuchus and Marasuchus current and old). The reader takes the model's own folder first, then the shallowest path, as OpenSim does.
- None of the BodyParts3D muscle meshes is closed (watertight); they need repair before volume measurements.
- Some ape muscles tie 3 against 3 donors between two via-point bone sequences (AM, AL, VI); the first sequence seen wins.
- Some "pelvis" meshes hold much more than the pelvis: the alligator's and tinamou's whole body, the mouse's torso, the crocodile's trunk (up to 13 femur lengths long). Bone fitting keeps only the part within 1.5 femur lengths of the hip.
- The sheep femur and patella meshes contain sliver triangles reaching 0.3 to 0.5 m away. They have no area, so surface sampling ignores them, but vertex extents are wrong.
- Two model joint centres lie far from their bones: the rat knee (86% of a femur length from the femur) and the guinea fowl ankle (111% from the tibiotarsus). Bone fitting uses the bone contact point there instead.
- The alligator has no separate foot: "Pes_digit" is the whole foot and is labelled toes.
- BodyParts3D meshes are open and in many pieces; a generalised winding number (libigl) fills them. Its right leg has no lumbar spine, sacrum or toe bones, so psoas has no bone at its upper end.
- The rat volume file names bones only by number. By position: `mesh01` is the pelvis half on the leg's side (`Rat_pelvi1` its mirror copy), `mesh02` the femur, `mesh04` the tibia, `subdivis00/01` the patella and a sesamoid, `Rat_skel*` the foot, `Rat_vert*` the spine. `rectus fem` repeats `M.rectus f` and is left out.
- The rat's real muscles overlap each other (8% of their voxels lie in two muscles; plantaris is 85% inside the medial gastrocnemius), so grown muscles, which cannot overlap, cannot reach a Dice of 1 there.
- BodyParts3D muscles are bellies with partial tendons: gastrocnemius and soleus stop before the Achilles tendon (their ends lie on the tibia), the quadriceps are in pieces even on a 1 mm grid, TFL ends on the iliotibial band, and the sartorius, extensor digitorum longus and lateral gastrocnemius meshes touch no bone at one end. Tendons a few millimetres thick break apart on coarse grids; the fibre stage gives each real muscle its own grid down to 0.43 mm.

**SimTK files:** downloaded by hand on 1 December 2026 (SimTK needs a free account) (mouse, rat, cat, horse, sheep, guinea fowl, emu) and added to the dataset.

**Still blocked or missing:** gorilla (Goh) model in the PMC supplement (PMC returned a web page instead of the zip); Nile crocodile (Wiseman) model file not deposited; PeerJ and Deep Blue pages (403). Chimpanzee page on SimTK lists no file. Alligator scans and meshes also on MorphoSource (projects 000769012, 000524252), not opened.

## 2. Muscle volumes (shapes)

| What | Content | Licence | Check | Link |
|---|---|---|---|---|
| Visible Human lower limbs | per person 76 muscles, 28 bones, 8 ligaments; STL; 144 and 211 GB; no attachment sites mentioned | OK, CC BY 4.0 | [V] | https://digitalcommons.du.edu/visiblehuman/ |
| BodyParts3D | separate muscle and bone OBJ meshes (reduced); right leg extracted: 41 muscles, 12 bones, none closed | OK, CC BY 4.0 (licence page read) | [I] | https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html |
| Z-Anatomy | human Blender atlas | SA, CC BY-SA 4.0, some parts non-commercial | [V] | https://github.com/Z-Anatomy/The-blend |
| Rat hind limb | about 35 named muscle meshes with bones; slides with origins and insertions | OK, CC BY 4.0 | [I] converted | https://doi.org/10.6084/m9.figshare.19228611 |
| Australopithecus (Lucy) | muscle volumes reconstructed by hand, FBX and Maya | OK, CC BY 4.0 | [I] names only | https://doi.org/10.6084/m9.figshare.23266566 |
| Scapula attachment areas, hominoids | origin area meshes, 3D | ? | [X] paper 403 | https://onlinelibrary.wiley.com/doi/10.1111/joa.14199 |
| Crocodile hind limb diceCT | muscle shapes | ? deposit not found | [S] | https://researchonline.ljmu.ac.uk/id/eprint/22870/ |

## 3. Anatomy knowledge (text, not geometry)

| What | Content | Licence | Check | Link |
|---|---|---|---|---|
| Vertebrate muscle homology | 42 hind-limb muscle groups, 167 in all files; per muscle: layer, origin and insertion bone, synonyms, per-species records; 20 clades, 175 species entries | ? no licence file | [I] | https://github.com/paleomitchelljs/comparative |
| Tetrapod limb muscle tables | homologous names per clade; origins and insertions not listed | ? open access | [V, partly S] | https://www.mdpi.com/1424-2818/13/8/393 |

## 4. Skeletons to use as input

| What | Content | Licence | Check | Link |
|---|---|---|---|---|
| Visible Human bones | 142 and 143 separately labelled bones, STL, STEP | OK, CC BY 4.0 | [V] | https://huggingface.co/datasets/BoneHub/visible-human-3d-models |
| Smithsonian 3D | 3,451 GLB; listed ones are mostly single bones | OK, CC0 | [V] dataset card | https://huggingface.co/datasets/cfahlgren1/smithsonian-3d-glb |
| oVert / MorphoSource | thousands of vertebrate CT scans | RES by default, per item | [S] | https://www.morphosource.org |
| Unitree URDFs | `robots/` folder | OK, BSD-3 | [I] | https://github.com/unitreerobotics/unitree_ros |
| Truebones Zoo skeletons | animal motion skeletons | ? | [S] | https://huggingface.co/datasets/Tevior/TopoSlots-MotionData |
| Dog passive joint ranges; joint mobility method | limits | ? | [S] | https://pmc.ncbi.nlm.nih.gov/articles/PMC5696129 ; https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxkx1 |

glTF: core format has no joint types or limits; a Khronos physics extension with joint limits is still a draft [S]. So limits must come from a side file or user confirmation. Not confirmed from the specification text itself.

## 5. Software

| Purpose | Tool | Licence | Check |
|---|---|---|---|
| Physics, muscles | MuJoCo; OpenSim core; Newton | OK, Apache 2.0 | [V], Newton [I] |
| Fast differentiable human muscles | DiffNeuSim | code OK, bodies RES | [V] |
| Pneumatic muscle robots in MuJoCo | EquiMus | OK, MIT | [V] |
| Human walking prediction | PredSim | SA, AGPL-3.0, needs MATLAB | [V] |
| URDF reader | yourdfpy | OK, MIT | [V] |
| Meshes | trimesh; manifold (exact boolean); CoACD; Warp; libigl | OK MIT; Apache; MIT; Apache; MPL-2.0 (some GPL) | [V] |
| Optimisers | HiGHS; OR-Tools | OK, MIT; Apache | [V] |
| Sparse solves (fibre field) | pyamg (algebraic multigrid) | OK, MIT | [I] |
| Muscle shapes in Blender | MyoGenerator | SA, GPL-3.0 | [V] |
| Muscle models in Blender | MuSkeMo | ? no licence | [V] |
| Retarget motion to robots | soma-retargeter, SOMA-X | OK, Apache 2.0 | [I] |
| Mesh self-intersection repair | instant-mesh-intersection-repair | ? no licence file | [I] |
| Find joints in an unrigged mesh (later) | UniRig code and weights MIT; MagicArticulate code Apache; data Articulation-XL2.0 CC BY 4.0 (source meshes' licences not stated) | OK / ? | [V] |
| Printable soft muscle from a volume | Yoshimura 2026 method | paper CC BY; data zenodo 18802152 [X, not opened] | [I] PDF |

## 6. Methods to borrow (read partly)

- Attachment transfer between humans by reshaping bones: about 69% within 15 mm [S]. https://www.researchgate.net/publication/259505731
- Muscle transfer that keeps function, same structure needed: https://arxiv.org/abs/2007.15311 [V, partly S]
- No intersections by giving each point to one tissue: https://arxiv.org/abs/2106.05161 [V]
- Wires that do not cross, up to 6, no thickness: https://arxiv.org/html/2507.04235v1 [V]
- Constraints: diffusion often breaks non-overlap rules; the authors prefer building step by step: https://arxiv.org/abs/2512.01242 [V]
- Bone shape matching (functional maps) for landmark transfer: https://www.biorxiv.org/content/10.1101/2024.05.22.595350v2.full [S]
- Muscle path calibration with gradients; geodesic wrapping (DGEL, open source): https://link.springer.com/article/10.1007/s11044-025-10055-3 [S]
- Fibres as streamlines of a Laplace field inside the muscle, uniform inflow over the origin attachment and outflow over the insertion, no flow elsewhere (used in milestone 4b; method only): Choi & Blemker 2013, PLoS ONE 8:e77576, https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0077576 [V]
- Fibre points following two bones with a weight that changes along the fibre, f(t) = a t² + b t + c (used in milestone 4b; the paper prints b = −a + 1, but f(1) = 0 needs b = −a − 1): Modenese & Kohout 2020, Ann Biomed Eng 48:1793, CC BY 4.0, https://pmc.ncbi.nlm.nih.gov/articles/PMC7280327 [V]. Their repository (ComputationalBiomechanics/3d-muscles) was checked on 3 December 2026 and not used: MATLAB and OpenSim 3.3 analysis only, the fibre generator not released, per-motion tables for four hip muscles, LHDL data under CC BY-NC-SA 2.0.

## 7. Actuator numbers for the "generic" settings

| Source | Numbers | Check |
|---|---|---|
| Festo fluidic muscle datasheets | maximum contraction 20% (5 mm) or 25% (10, 20, 40 mm); best efficiency below 9%; 1500 N (20 mm) and 6000 N (40 mm) at 6 bar; widens while shortening, 24, 40 and 80 mm given for 10, 20 and 40 mm types | [S] https://ftp.festo.com/public/PNEUMATIC/SOFTWARE_SERVICE/Documentation/2026/PT/DMSP_EN.PDF |
| Natural muscle | 0.1 to 0.35 MPa, 20 to 40% | own notes |
| Yoshimura lattice with wire | bowden efficiency 0.738 at 0 degrees, 0.480 at 120 degrees (20 N) | [I] |

**Warning:** an earlier, unpublished leg prototype failed at 25% stroke and only became solvable at 35% after other changes, so a Festo-like limit may rule out many anatomical layouts.

## Not found or not checked

Licence texts behind SimTK links; rabbit, lizard, elephant, pig, marsupial leg models with open files (searched, none found); kangaroo (data on Figshare, no muscle model); muscle thickness for most animals (see plan, "What the data can and cannot teach").
