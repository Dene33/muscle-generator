# Milestone 1: first picture (gibbon), 2 December 2026

Made by `analysis/m1_first_picture.py` (about 3 minutes, processor only, under 2 GB memory) and `analysis/render_glb.py` (Blender, Cycles on the processor).

| File | Content |
|---|---|
| `gibbon.glb` | Gibbon bones; 30 muscle volumes (closed meshes, `muscle_*`); 36 muscle lines with thickness (`line_*`). Each node's `extras` holds group, attachment bones and points, target and reached volume, strength at 0.3 MPa |
| `gibbon_volumes_sheet.png`, `gibbon_lines_sheet.png` | Four views each |
| `report.json` | All numbers below, per muscle |

**How it was made:** the gibbon's own muscles were hidden. Bones of six other apes were fitted onto the gibbon's bones and their muscle points carried over; ends and middle points are medians over the donors, ends snapped onto the bone. Paths were pushed out of bone. Each muscle's target volume is the human volume of that muscle (Rajagopal 2016 model, force × optimal fibre length ÷ 60 N/cm²) scaled by leg length cubed. Volumes were grown on a 1.1 mm grid where every cube belongs to at most one muscle. The long toe extensor and flexor each have one belly and four tendons.

**Results**

| Check | Result |
|---|---|
| Overlap between muscle volumes (exact mesh intersection, 124 neighbouring pairs) | 0 |
| Muscle surface deeper than one grid cube inside bone | at most 0.2% of a muscle's surface; deepest 1.2 mm |
| Both ends on the correct bone | 36 of 36 |
| Distance from the real gibbon attachments, share of femur length | median 4.2%, 90% 7.0%, worst 11.9% |
| Volume reached ÷ target | median 0.99; flexor hallucis longus 0.61, six more off by 10 to 25% |
| Lines farthest from bone | gracilis 25 mm (real gibbon model: 29 mm) |

**Judgement (assistant, first):** it reads as a gibbon leg and is buildable in this pose. It does not yet look like anatomy: bellies are spindles and eggs; flat muscles (gluteals, adductor magnus) should be sheets spread over the bone; tendons are lines, not shapes. Shape is the work of milestone 4.

**Limits:** one pose only; donors share the gibbon's template, so the attachment score is easier than a real test; human volume proportions are assumed for a gibbon; the pectineus volume comes from a BodyParts3D mesh, not Rajagopal.
