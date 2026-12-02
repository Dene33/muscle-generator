# Muscle generator: overall idea and high-level plan

Version 1, 1 December 2026 (after the user's second set of answers). Resources: `resources.md`. Numbers marked (proposal) are not agreed yet.

## Goal

Given a skeleton, generate muscles with their connection points on the bones, buildable as a robot and as close to real anatomy as that allows.

## Decisions made by the user

| Topic | Decision |
|---|---|
| Use | A robot to be built |
| Actuator | Generic settings, **not tied to muscles that exist today**; future designs must fit by changing numbers |
| Robot legs | Muscles replace the motors |
| Reshaping bones | Amount set by the user |
| First success | Looks like anatomy; strength is reported, not required |
| Output | Lines with thickness, and closed volumes as in film VFX |
| Muscles per leg | Like real legs (found: 22 to 50, see below) |
| Species | One entity: every muscled animal is a variation of the same plan |
| Judge | First the assistant, then the user |
| Compute | Laptop now, rented GPUs if needed |
| Goal of the layout | Look like real anatomy |
| When they conflict | Buildable wins: no intersections, and actuator limits are hard rules |
| Muscle count | User sets a maximum; similar muscles are merged |
| Input | URDF, or glTF with rig and mesh; joint types and limits; bone meshes |
| glTF without a rig | Later |
| Skeletons | Humans and animals first; robots (skeleton extracted, motors thrown away) are nice to have, later |
| First region | Hind limb or leg |
| Bones | May be reshaped freely |
| Data licences | Not a limit for collecting; labels kept, because releasing or selling a model trained on research-only data may not be allowed |
| New data | None for now |

## What goes in and out

**In:** bones as meshes, joint tree, joint axes and limits, actuator settings, maximum number of muscles.
**Out, per muscle:** origin area (bone and patch), insertion area, guide points, thickness along the path, strength; plus the edited bone meshes. File formats are an open question.

## One entity, many bodies

All species share one **muscle plan**: a fixed vocabulary of homologous muscles (42 hind-limb groups in the homology dataset). A species is that plan with some muscles merged, split, moved or missing, on bones of other proportions. So the model has one set of muscle slots, reads the skeleton, and answers for each slot: present or not, origin patch, insertion patch, path, thickness. Testing means leaving one species out and predicting it from the rest. This holds for animals with bones inside. Insects and crabs carry muscles inside their shell and are a different plan; they are outside version 1.

## What real legs need (measured, `analysis/real_legs.py`)

| Leg | Muscle lines | Stroke needed, one joint at a time: middle muscle / top 10% | Muscles that fit a 25% / 35% / 50% limit |
|---|---|---|---|
| Dog | 22 | 18% / 44% | 55% / 77% / 95% |
| Ostrich | 34 | 33% / 63% | 38% / 59% / 71% |
| Human (MS-Human-700) | 50 | 27% / 45% | 46% / 72% / 94% |

Stroke = shortening of the whole path, tendon included, so a real belly needs more. Moving all joints at once through their full range needs more still (human middle muscle 41%). Other counts: rat 38, mouse 39 or 44, tinamou 36, crocodile 47, Coelophysis 33.

**Overlap:** when each muscle is a straight round rod with the model's strength, every muscle in all three legs touches another, at 0.3 and at 0.6 MPa (human 239 and 184 of 1225 pairs). Dog forces are not measured, so its thickness is not reliable. So "no intersection" cannot be reached with straight round rods; muscles must be **shaped** (flattened, curved, sharing space), as in VFX volumes.

## Overall idea

1. **Borrow:** find the closest known anatomies and carry their attachments over to the new bones.
2. **Choose:** merge or drop muscles until the maximum count is met.
3. **Route:** draw each muscle's path around the bones.
4. **Thicken:** give each muscle the volume its actuator needs; divide space so that no two share it.
5. **Check:** bend every joint through its limits; test overlap, stroke, thickness.
6. **Repair:** move attachments, change the path, reshape bones, or drop the muscle. Return to 3.
7. **Learn:** train on the results only where steps 1 to 6 need a better guess.

A generator (step by step, or diffusion) comes after a working pipeline, because few real examples exist.

## High-level plan

| Stage | Work | Passes when (proposal) | Stop if (proposal) |
|---|---|---|---|
| 0. Specify | Fix the file schema, units, metrics and 5 test skeletons | You approve the specification | |
| 1. Dataset | Convert the open leg models into one format; add homology names; sort out licences | At least 6 species load, every attachment lies on the right bone | Fewer than 4 usable species |
| 2. Baselines, no learning | Transfer from the nearest species; copy the nearest muscle | Leave-one-species-out numbers exist | |
| 3. Checker | Overlap, stroke, thickness, over the joint range | Agrees with a hand-made test set | |
| 4. Pipeline | Choose, route, thicken, repair, reshape | On a held-out species: no overlap in unseen poses, within actuator limits, count under the maximum | Cannot reach zero overlap on any leg |
| 5. Learned attachments | Predict attachment patches and origin-insertion pairs by masking | Beats both baselines on held-out species | Does not beat the better baseline |
| 6. Generator | Step-by-step builder, or diffusion if variety is needed | Beats the pipeline on anatomy score at equal validity | Does not |
| 7. Robot legs | Map a humanoid robot URDF to human bones; run the pipeline | Reviewed by a person who builds robots | |
| 8. Hardware | Build one joint with a real actuator | Moves as predicted | |

Stages 2 and 3 are cheap and can stop the project early.

## How "looks like real anatomy" could be measured (proposal)

- Share of muscles whose origin and insertion are on the correct bone.
- Distance of each attachment from the real one, divided by bone length.
- Share of real muscle groups present, after merging.
- A blind judgement by an anatomist or a veterinary or sports-medicine professional.

## Main risks

1. **Few species.** Sixteen leg models with a download, three inspected (see resources). Homology tables add names and bones for 20 clades, not positions.
2. **Anatomy versus actuators.** At a 25% limit only 38 to 55% of real leg muscles fit even one joint at a time. The limit is a setting, and the default is natural muscle.
3. **Robots are not bones.** Later stage: take joint axes and limits from the URDF, replace links by bone-like shapes.
4. **Reshaping bones changes the problem.** It can alter masses, limits and clearances in the URDF.
5. **Licences.** Some of the best data is research-only or unclear.
6. **Measurement.** Looking right and being buildable can disagree; both must be scored.

## Useful but not needed for version 1

- DiffNeuSim (30 Nov 2026): fast differentiable simulator for human muscle bodies. Checks how a finished layout moves. It does not create muscles: gradients are shown for excitations, not for attachments; no general importer; bodies are non-commercial; paths use via points, no wrapping.
- EMG, motion data, Myodyssey: for moving the muscles later.

## Actuator settings (proposal)

Three presets, all editable, none built in:

| Preset | Stress | Stroke limit | Use |
|---|---|---|---|
| Natural muscle | 0.3 MPa (range 0.1 to 0.35, own notes) | 40% (range 20 to 40, own notes) | Default |
| Fluid muscle today | from a datasheet the user picks | 20 to 25% (search summary) | Check what can be bought |
| Free | none | none | Pure anatomy, future muscles |

## Answered by finding out

- **Muscles per leg:** 22 to 50 in real legs; default = the count of the closest bodies, under the user's maximum.
- **Actuator:** presets above; the stress-test of stroke uses one joint at a time first, then combinations.

## Remaining questions

1. Are animals with bones inside enough for version 1 (no insects, crabs, octopuses)?
2. Must the volumes be one closed mesh per muscle, and which file formats: GLB, FBX, USD, OBJ?
3. Thickness for a robot: is one round cross-section per muscle acceptable at first, or must volumes be shaped from the start? The overlap result says shaped.
4. May the tool read a small side file with joint types and limits when glTF has none?
5. Is the natural-muscle preset right as the default?
