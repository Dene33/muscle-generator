# Muscle generator: refined plan

Version 2.7, 3 December 2026 (data, first picture, borrowing, shape baselines and fibres done; code tested and reproducible). Earlier versions are in git history. How to run: [README.md](README.md). Data and links: [resources.md](resources.md). Gate numbers marked (proposal) are not agreed yet.

## Goal

Give it a skeleton. It returns muscles as shaped volumes with their attachment areas on the bones: as close to real anatomy as possible, but always buildable (no overlaps, within the actuator limits).

## Decisions

| Topic | Decision |
|---|---|
| Use | A robot to be built; muscles replace motors |
| First success | Looks like anatomy; strength only reported |
| Conflict | Buildable wins |
| Species | One entity; animals with bones inside only |
| First region | Hind limb or leg |
| Input | Bone meshes and joints, from URDF or rigged glTF; joint types and limits in a separate file when the skeleton has none |
| Input later | glTF without a rig; robot URDFs (motors removed) are nice to have |
| Output | Lines with thickness, and closed volumes; `.glb` only for now, other formats must be easy to add |
| Shape | Shaped volumes from the start, not round rods |
| Muscle inside | A bundle of fibres through each grown volume, from attachment area to attachment area; fibres stay inside their muscle, so zero overlap carries over |
| Actuator | Editable settings, default natural muscle, never tied to a product |
| Muscle count | User's maximum; default like real legs (20 to 50) |
| Reshaping bones | Amount set by the user |
| Data | Existing data only; licences kept as labels |
| Licence | Code Apache-2.0; anything built from the full data is non-commercial for now. Once the pipeline is settled, train the model on permissively licensed data only |
| Compute | Laptop; rent if needed |
| Judge | Metrics and renders first, then the author by eye |

## Actuator presets

| Preset | Pull per area | Shortening | Meaning |
|---|---|---|---|
| **Natural muscle (default)** | 0.3 MPa | up to 40% | Like an animal's muscle |
| Air muscle sold today (called "fluid muscle" in version 1) | from a datasheet | 20 to 25% | A rubber hose in a fibre net; air makes it fatter and shorter |
| Free | none | none | Pure anatomy, or muscles not invented yet |

A preset is a row of numbers. A new muscle type needs a new row, not new code.

## What the data can and cannot teach

| Fact | Consequence for the plan |
|---|---|
| 37 species, one leg each, 24 living; 35 with anatomical muscles (horse and emu lump muscles by action) | Enough for transfer and a small model, not for a large generator |
| 13 are extinct; their muscles are guesses made from living relatives | May be used for training, never as the truth in a test |
| The seven apes and monkeys use the same 36 muscle names and one lab's method; the 13 Allen bodies also share a method | Testing one ape against the other apes is too easy. **Tests must hide a whole group** |
| Mammals with paws or hooves: dog, cat, sheep, mouse, rat, kangaroo rat | Now a real group of six; the horse adds bones only |
| 7 of the 42 homology groups occur in all 35 legs, 12 in at least 32 (`data/legs/coverage.json`) | The shared "muscle plan" is real; group-specific muscles (gluteus maximus in mammals, ambiens in reptiles and birds) are slots that switch on or off |
| A missing muscle in a model is not always missing in the animal (ape models leave out the obturators) | "Absent" is learned from modellers' choices; treat it with care |
| Attachments are points, not areas | Areas are grown on the bone around the points (milestone 4b: footprints as wide as the muscle's end) |
| Muscle volumes for human (41), rat (about 35) and Lucy (about 45, guesses) | Shapes cannot be learned across species; build them by rule, compare with human and rat |
| Per-muscle strength in 11 anatomical legs: human, cat, sheep, mouse, rat, kangaroo rat, ostrich, tinamou, guinea fowl, alligator, crocodile; none in the apes, dog, frog, chicken, pheasant or extinct ones | Thickness comes from a rule fitted on these 11 |
| Big tail muscle (CFL) starts on tail bones | If the skeleton has no tail: move it to the pelvis or drop it |
| Model muscle lines are lines of force, not belly centrelines: 1.5 to 3.5 cm beside the real belly, belly and tendon not marked (human model against BodyParts3D) | Where a belly sits must be learned from real shapes (human, rat) or given by the user |
| MS-Human-700's leg is the Rajagopal 2016 leg: 39 shared muscles with the same bones and attachment points (median difference 0 mm; five knee muscles up to 11 mm); psoas split into 11 slips | One human reference for moment arms, not two |
| BodyParts3D muscles are bellies with partial tendons: gastrocnemius and soleus stop before the Achilles tendon, the quadriceps are in pieces even at 1 mm, TFL ends on the iliotibial band; the right leg has no lumbar spine, sacrum or toe bones | Some real-shape fibres cannot reach their bone, and some model lines have no bone at one end |

## The pipeline

1. **Read** the skeleton and its limits.
2. **Match bones:** which bone is pelvis, thigh, shank, foot; put each in a standard frame.
3. **Borrow** attachments from the most similar bodies, one slot per shared muscle (42 groups).
4. **Choose** until the count is under the maximum: merge similar, drop weak.
5. **Route** each path around the bones.
6. **Grow volumes:** every bit of free space around the bones belongs to one muscle at most, so overlap is impossible by construction in that pose. Each muscle owns a path from bone to bone and a footprint on each attachment bone.
7. **Fibres:** a bundle of fibres traced through each volume from footprint to footprint, bound to the bones so they can follow the joints.
8. **Bend and check** every joint: overlap, shortening, squeezing.
9. **Repair:** move points, change paths, reshape bones, merge, drop. Back to 5.
10. **Write** `.glb` plus a report.

Learning enters only at steps 3 and 4, and only if it beats plain borrowing.

## Files

- **Inside:** one format, `leg.json` (schema in `src/musclegen/leg.py`). Still to add: attachment area, volume mesh, fibres, strength per muscle.
- **Readers:** OpenSim, MuJoCo, SIMM (done, training data); URDF, glTF (to do, user input).
- **Limits file:** `limits.json`, one entry per joint: name, type, axis, lower, upper (to do).
- **Writers:** a registry, one function per format (`src/musclegen/export`). `.glb` done: each muscle is a named mesh plus a tube, or a set of fibre lines (glTF lines); numbers in the node's `extras`.

## Milestones

| # | Work | Passes when (proposal) | Stop or change if |
|---|---|---|---|
| **1. First picture (done 2 Dec)** | Gibbon hidden; muscles borrowed from six apes; volumes grown in one pose; `.glb` written | Zero overlap: yes (124 neighbouring pairs, exact intersection). Both ends on the right bone: 36/36. Attachment error vs the real gibbon: median 4.2% of femur length, worst 11.9%. Volume reached/target: median 0.99, FHL 0.61. Looks like a leg: yes. Looks like anatomy: not yet; bellies are spindles and eggs, sheet muscles (gluteals, adductor magnus) should spread over the bone. Limits: one pose; donors share the gibbon's template; human volume proportions assumed. Numbers: `metrics/m1.json` | |
| **2. Dataset (done 2 Dec)** | All bodies into `leg.json`; faults listed; muscle names mapped to the 42 groups | Passed: 37 species load; 96% of ends within 5%; 98% of muscles mapped (`metrics/build.json`) | |
| **3. Borrowing baselines (done 2 Dec, stop rule met)** | Each of 18 living legs gets every other leg as donor (612 pairs). Bones fitted one by one, anchored on the joint centres. A copy: scale and turn the bone of the donor nearest in limb proportions, among the closest relatives left. B bend: the same, plus stretch (affine). Also vote (per muscle group, the donor whose points agree most with the others) and best donor (an upper bound that peeks at the answer) | Reported. Median distance from each real attachment to the borrowed one, % of femur length, own group seen → hidden (vote): apes and monkeys 5 → 14; birds 17 → 25; crocodiles 26 → 34; dog 17, kangaroo rat 21, frog 14 (no other member to hide). All 18, group hidden: copy 21, bend 21, vote 18, best donor 18, a typical donor 31. Both ends on the right bone: 88%. Bending does not beat copying. Same-lab donors are much closer (apes 5; Allen's dinosaurs to his chicken, pheasant, crocodile 10 to 15) than other labs (birds from five labs 17). Numbers: `metrics/m3.json`; picture: `results/m3/donors.png` | Met: across groups the error is about 3 times larger (apes). Borrow from the target's own group; across groups borrowing finds the right bone, not the right spot |
| **4. Volumes (done 2 Dec, stop rule met with model lines)** | Muscles grown on the BodyParts3D human and the rat skeletons and compared voxel by voxel with the real muscles (Dice). Rule chosen on the human: belly along the whole line, flatter width profile (ends 60% of the middle). Tried and dropped: a limb envelope, a pull towards bone, flattening, resting on bone, moving the line into its grown volume | Given each real muscle's centreline: human median 0.64 (90% of muscles above 0.5), rat 0.59 (91%; the rat was not used to choose the rule). Zero overlap. Given the human model's lines of force instead: 0.28 (10% above 0.5). Grown shapes are tubes along the line; real cross-sections are packed polygons, crescents and sheets (gluteals). Numbers: `metrics/m4.json`; pictures: `results/m4/*_slices.png` and `.glb` (grown and real muscles together) | Met with model lines (0.28, below 0.3). The growth rule is not the problem: model lines run 1.5 to 3.5 cm beside the real bellies and do not mark where the belly ends and the tendon starts |
| **4b. Fibres (done 3 Dec)** | Each muscle becomes a bundle of 64 fibres: a Laplace field inside the volume with uniform inflow over the origin area and outflow over the insertion (Choi & Blemker 2013), streamlines traced from footprint to footprint. Growth changed for it: muscles are face-connected, own a path from bone to bone and a footprint on each attachment bone, and lines are extended to their attachment points. Fibres follow the bones by a two-bone blend weighted along the fibre (Modenese & Kohout 2020). Moment arms compared with MS-Human-700 (MuJoCo, with wrapping and the coupled knee). Five cases: human real shapes, grown along real centrelines, grown along model lines; rat real and grown | Passed: fibres inside their own muscle 100%, none in bone or another muscle (grown cases). Completion 100% grown, 99.7% human real (rat real 81%, not gated). Fibres end on the right bones: 100%. M4 Dice did not drop: human centre 0.644 → 0.650, rat 0.590 → 0.596, model 0.278 → 0.278; ends touching bone 0.98 (human centre). Moment-arm signs agree with MS-Human-700: real shapes 97% (34 pairs), centre 95%, model lines 97%. Byte-identical for any worker count or hash seed; 114 s, 1.5 GB per process. Accepted as a known limit (5 Dec), not carried into 5 as a target: median moment-arm error 12.0 mm on real shapes, 13.5 mm along real centrelines (proposal 10 mm); MS-Human-700's own lines drawn straight in this frame are already 8.6 mm off its wrapped values, and the binding does not explain it (nearest-bone binding gives 13.5 mm). Not met: bundle mean against its own model line 3.7 mm (proposal 3 mm). Every muscle has at least 20 fibres only for the rat grown; human centre 39 of 41, model lines 47 of 50, real shapes 33 of 41: those ends have no bone in BodyParts3D (no lumbar spine, sacrum, toes, Achilles tendon, quadriceps tendon). Motion check (reported): at 90° knee and 60° hip the worst muscles have 40 to 80% of fibre points inside bone and fibres stretch to 1.8 to 2.0× and squeeze to 0.25 to 0.5× near the joints, the two known failures of the binding. Numbers: `metrics/m4b.json`; fibres in `results/m4b/*.glb` | Not met: sign disagreement 3% (limit 25%); footprints raised Dice; completion above 90% wherever bones exist; fibre moment arms spread 15 to 17 mm across a bundle in every case, grown tubes included |
| **5. Motion** | Fibres follow the joints, volumes rebuilt around them; check poses not used in building. Start from the 4b baseline: stop fibres entering bone and sticking near joints, and move the patella with the knee | Zero overlap in unseen poses; shortening within the preset | Not reachable on a human leg with 20 muscles |
| **6. Repair** | Count limit, moving points, bone reshaping slider | Milestone 5 holds for dog, ostrich and human under a user maximum | |
| **7. Learning** | Masked model fills in hidden muscles and points | Beats the better baseline with a whole group hidden | Does not: keep borrowing |
| **8. Tool** | Command line: skeleton + limits + settings in, `.glb` + report out | Five test skeletons work | |
| **9. Robots (nice to have)** | URDF in, motors removed, bones invented around the links | | |
| **10. Hardware (later)** | One joint with a real actuator | | |

**Five test skeletons (proposal):** a hidden ape, dog, ostrich, alligator, and a made-up creature with stretched bones.

Hardest step: 5. No tool found so far keeps thick muscles overlap-free through the whole motion of a leg.

## How "looks like anatomy" is measured (proposal)

- Share of real muscle groups present.
- Share with both ends on the correct bone.
- Distance from the real attachment, divided by bone size (the data itself is about 0.5% off the bone, so differences under 1% mean nothing).
- Shape overlap with real volumes (human, rat).
- Judgement on rendered pictures.

## Risks

1. **Motion overlap** (milestone 5).
2. **Same-lab data:** scores may look good because the sources share a template.
3. **Few non-primate mammals.**
4. **Anatomy versus stroke:** at 40% some real muscles still do not fit; they must be rerouted or dropped.
5. **Licences:** CC BY, CC0, MIT and Apache sources cover most of this; frog, homology table and cat-balance show no licence, and sheep and emu are non-commercial, so a released model should leave them out or ask. The repository therefore holds code and aggregate metrics only: no source data, meshes, pictures or per-muscle results.

## Next

Chosen order (3 December): fibres (4b, done), then motion (5), then learning where bellies sit from the real human and rat shapes. Open for motion: fibres do not wrap around bone, so moment arms of muscles that wrap in the model (tibialis anterior at the ankle, hamstrings and gluteus maximus at the hip) come out smaller; the patella moves rigidly with the tibia, so quadriceps knee moment arms are reported apart.
