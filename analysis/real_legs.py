"""What do real leg muscles need? Right leg only, neutral other joints. Run: python -I real_legs.py <models folder>
stroke = (longest - shortest whole path) / longest, joints sampled independently through their full ranges.
Whole path includes tendon, so a real belly (shorter than the path) needs MORE than this. Full independent ranges exceed normal use."""
import sys, os, re, glob, numpy as np, mujoco
B=sys.argv[1]; rng=np.random.default_rng(0); SIG=.3e6
def eqjoint(m):
    out=[]
    for e in range(m.neq):
        if m.eq_type[e]==mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]: out.append((m.eq_obj1id[e],m.eq_obj2id[e],m.eq_data[e][:5].copy()))
    return out
def segdist(a0,a1,b0,b1):
    u,v,w=a1-a0,b1-b0,a0-b0; a,b,c,d,e=u@u,u@v,v@v,u@w,v@w; D=a*c-b*b
    s=np.clip((b*e-c*d)/D if D>1e-14 else 0,0,1); t=np.clip((b*s+e)/c if c>1e-14 else 0,0,1); s=np.clip((b*t-d)/a if a>1e-14 else 0,0,1)
    return np.linalg.norm(w+s*u-t*v)
def run(name,path,jpat,tpat=None):
    m=mujoco.MjModel.from_xml_path(os.path.join(B,path)); d=mujoco.MjData(m)
    jn=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i) or '' for i in range(m.njnt)]; tn=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_TENDON,i) or '' for i in range(m.ntendon)]
    eq=eqjoint(m); dep={a for a,_,_ in eq}
    J=[i for i,x in enumerate(jn) if re.search(jpat,x) and m.jnt_limited[i] and i not in dep]
    def lengths(qp):
        d.qpos[:]=qp
        for a,b,c in eq:
            x=(d.qpos[m.jnt_qposadr[b]]-m.qpos0[m.jnt_qposadr[b]]) if b>=0 else 0.; d.qpos[m.jnt_qposadr[a]]=m.qpos0[m.jnt_qposadr[a]]+sum(c[k]*x**k for k in range(5))
        mujoco.mj_kinematics(m,d); mujoco.mj_comPos(m,d); mujoco.mj_tendon(m,d); return d.ten_length.copy()
    base=lengths(m.qpos0); X=[]
    for _ in range(1500):
        q=m.qpos0.copy()
        for j in J: q[m.jnt_qposadr[j]]=rng.uniform(*m.jnt_range[j])
        X.append(lengths(q))
    Y=[]                                                       # gentler test: one joint at a time from neutral
    for j in J:
        for u in np.linspace(0,1,13):
            q=m.qpos0.copy(); lo,hi=m.jnt_range[j]; q[m.jnt_qposadr[j]]=lo+u*(hi-lo); Y.append(lengths(q))
    Y=np.array(Y); X=np.array(X); ex=X.max(0)-X.min(0); T=[i for i in range(m.ntendon) if ex[i]>1e-3*base[i] and ex[i]>5e-4 and (tpat is None or re.search(tpat,tn[i]))]
    st=(ex/X.max(0))[T]
    s1=((Y.max(0)-Y.min(0))/Y.max(0))[T]
    F=np.full(m.ntendon,np.nan)
    for a in range(m.nu):
        if m.actuator_trntype[a]==mujoco.mjtTrn.mjTRN_TENDON:
            g=m.actuator_gainprm[a]; F[m.actuator_trnid[a,0]]=g[2] if g[2]>0 else g[3]/max(m.actuator_acc0[a],1e-9)
    dia=2*np.sqrt(F[T]/(SIG if len(sys.argv)<3 else float(sys.argv[2]))/np.pi)*1000
    lengths(m.qpos0); P=[]
    for i in T:
        w=[k for k in range(m.tendon_adr[i],m.tendon_adr[i]+m.tendon_num[i]) if m.wrap_type[k]==mujoco.mjtWrap.mjWRAP_SITE]; p=d.site_xpos[[m.wrap_objid[k] for k in w]]
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; u=np.linspace(.2,.8,9)*s[-1]; P.append(np.array([np.interp(u,s,p[:,c]) for c in range(3)]).T)
    r=dia/2000; n=len(T); hit=0; deg=np.zeros(n,int)
    for i in range(n):
        for k in range(i+1,n):
            if not np.isfinite(r[i]+r[k]): continue
            dd=min(segdist(P[i][a],P[i][a+1],P[k][b],P[k][b+1]) for a in range(8) for b in range(8))
            if dd<.8*(r[i]+r[k]): hit+=1; deg[i]+=1; deg[k]+=1
    q=lambda x: np.nanpercentile(x,[10,50,90]).round(3)
    print(f'\n{name}: {n} muscle lines move the right leg; leg joints sampled {len(J)}')
    print('  stroke needed if the WHOLE path contracted, 10/50/90%:',q(st),' share under .20/.25/.35:',[round(float((st<x).mean()),2) for x in (.2,.25,.35)])
    print('  same, one joint at a time:',q(s1),' share under .20/.25/.35/.50:',[round(float((s1<x).mean()),2) for x in (.2,.25,.35,.5)])
    print('  force N 10/50/90%:',q(F[T]).round(0),'  diameter mm:',q(dia).round(0))
    print(f'  overlapping pairs, neutral pose, straight thick lines: {hit} of {n*(n-1)//2}; muscles with at least one overlap {int((deg>0).sum())} of {n}')
    return dict(stroke=st,names=[tn[i] for i in T])
print('note: dog forces come from a scale in the file, not from measured muscle, so dog thickness is not trustworthy')
run('DOG hind leg','MusculoskeletalDog/musculoskeletal_dog/models/dog_muscles_Millard.xml',r'(hip|knee|ankle|toe)_R')
run('OSTRICH leg','ostrichrl/ostrichrl/assets/models/ostrich/ostrich.xml',r'^r_(hip|knee|ankle|mtp)',r'^r_')
run('HUMAN leg (MS-Human-700)','MS-Human-700/MS-Human-700.xml',r'(hip_flexion_r|hip_adduction_r|hip_rotation_r|^knee_angle_r$|ankle_angle_r|subtalar_angle_r|mtp_angle_r)$',r'_r(_tendon)?$')
p=glob.glob(B+'/myo_sim/**/myolegs.xml',recursive=True)
for f in p[:1]:
    try: run('HUMAN leg (MyoSim)',os.path.relpath(f,B),r'(hip_flexion_r|hip_adduction_r|hip_rotation_r|^knee_angle_r$|ankle_angle_r|subtalar_angle_r|mtp_angle_r)$',r'_r(_tendon)?$')
    except Exception as e: print('MyoSim leg not loaded:',str(e)[:150])
if not p: print('\nMyoSim: no assembled myolegs.xml found')
