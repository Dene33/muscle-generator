"""Count what each OpenSim file holds: bodies, joints, coordinates with ranges, muscles, path points, wraps, meshes found on disk."""
import sys, pathlib, re, collections
import xml.etree.ElementTree as ET
root = pathlib.Path(sys.argv[1]); rows = []
for p in sorted(root.rglob('*.osim')):
    try: t = ET.parse(p).getroot()
    except Exception as e: print('UNREADABLE', p, e); continue
    ver = t.get('Version')
    mus = [e for e in t.iter() if e.tag.endswith('Muscle') or e.tag.startswith(('Thelen','Millard','Schutte','Rigid')) and 'Muscle' in e.tag]
    mus = [m for m in mus if m.find('.//GeometryPath') is not None]
    names = [m.get('name') or '' for m in mus]
    npts = [len([x for x in m.iter() if x.tag in ('PathPoint','ConditionalPathPoint','MovingPathPoint')]) for m in mus]
    wraps = sum(1 for e in t.iter() if e.tag in ('WrapCylinder','WrapEllipsoid','WrapSphere','WrapTorus'))
    bodies = [b.get('name') for b in t.iter('Body')]
    coords = [c for c in t.iter('Coordinate')]
    rng = sum(1 for c in coords if c.find('range') is not None and c.findtext('range').split() and c.findtext('locked','false').strip()!='true')
    meshes = {e.text.strip() for e in t.iter() if e.tag in ('geometry_file','mesh_file') and e.text and e.text.strip()}
    disk = {q.name.lower() for q in p.parent.rglob('*') if q.is_file()} | {q.name.lower() for q in p.parent.parent.rglob('*') if q.is_file()}
    found = sum(1 for m in meshes if pathlib.PurePath(m.replace('\\','/')).name.lower() in disk)
    r = sum(1 for n in names if re.search(r'(_r$|^r_|_R$|R$|^R_|right)', n)); l = sum(1 for n in names if re.search(r'(_l$|^l_|_L$|left)', n))
    force = [float(m.findtext('max_isometric_force','nan').split()[0]) for m in mus if m.findtext('max_isometric_force')]
    rows.append((p.relative_to(root), ver, len(bodies), rng, len(mus), l, sum(npts), wraps, f'{found}/{len(meshes)}', sum(1 for f in force if f>1.5), len(set(force))))
print('file | version | bodies | coords with range | muscles | left-named | path points | wrap objects | meshes found | forces>1.5 | distinct forces')
for r in rows: print(' | '.join(map(str, r)))
