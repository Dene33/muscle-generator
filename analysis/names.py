"""Map each model's muscle name to one of the 42 hind-limb homology groups of the `comparative` dataset.

record_for(family, name) -> (record or None, confidence, note)
confidence: 'high' = standard name, same group in the homology table;
            'medium' = homology debated or the muscle is a fused/partial one;
            'none' = not a muscle, a functional group, or unknown.
Families: 'archosaur' (crocodiles, dinosaurs, birds), 'alligator2025' (Iijima et al. labels), 'mammal', 'human', 'dog', 'frog', 'functional'.
Sources for the abbreviations: the models' own tables (alligator mtu table, guinea fowl architecture CSV, kangaroo rat spreadsheet) and the
standard abbreviations of Hutchinson-lab archosaur models. Homology groups follow `comparative/data/muscles-hindlimb.json`.
"""
import re

R = dict(PIFI='puboischiofemoralis-internus', PIFE='puboischiofemoralis-externus', IFEM='iliofemoralis', CF='caudofemoralis',
         IT='extensor-iliotibialis', ILFB='iliofibularis', FMT='femorotibialis', AMB='ambiens', ADD='adductor-femoris',
         ISTR='ischiotrochantericus', PIT='puboischiotibialis', FLEX='ischioflexorius', GMAX='gluteus-maximus', GAS='gastrocnemius',
         TA='tibialis-anterior', EDL='extensor-digitorum-longus-hl', FIB='fibularis-group', POP='popliteus', TP='tibialis-posterior',
         FDL='flexor-digitorum-longus-hl', FBS='flexores-breves-superficiales-pes', FBP='flexores-breves-profundi-pes',
         PP='pronator-profundus-pes', IC='interosseus-cruris', EDB='extensores-digitorum-breves-pes', AED1='abductor-et-extensor-digiti-i-pes')

def _rules(table):
    return [(re.compile(p, re.I), R.get(r, r) if r else None, c, n) for p, r, c, n in table]

TA_EDL = 'archosaur TA versus EDL labels are swapped between papers (Allen 2010; Hattori and Tsuihiji 2021)'
ARCHOSAUR = _rules([
    (r'^(IT\d*[ap]?|IC(_c[dr])?|ILPR.*|ILPO.*|IL[ap])$', 'IT', 'high', 'iliotibialis'),
    (r'^AMB.*$', 'AMB', 'high', 'ambiens'),
    (r'^(FMT.*|FT[IL].*_?[lmp]?|FTLD|FTM_[dmp])$', 'FMT', 'high', 'femorotibialis (guinea fowl FT* attach femur to patella/tibia)'),
    (r'^(ILFB.*|IF_[ap])$', 'ILFB', 'high', 'iliofibularis (guinea fowl writes IF_a, IF_p)'),
    (r'^IF$', 'IFEM', 'high', 'iliofemoralis (crocodile-line archosaurs)'),
    (r'^(IFE|ITC[ap]?|ITCA|ITCP|ITC_[dv]|ITCaa|ITCap)$', 'IFEM', 'high', 'iliofemoralis externus / iliotrochantericus caudalis'),
    (r'^(IFI(/PIFI1)?|ITCR(/PIFI2)?|ITCr|ITM(/PIFI2)?|PIFI\d?[ab]?)$', 'PIFI', 'high', 'puboischiofemoralis internus, bird iliofemoralis internus and iliotrochanterici cranialis and medius'),
    (r'^(PIFE\d|OL(/PIFE1)?|OM(/PIFE2)?|OM_[dv])$', 'PIFE', 'high', 'puboischiofemoralis externus / obturator lateralis and medialis'),
    (r'^(ISTR|ISF(/ISTR)?|ISF_[dv])$', 'ISTR', 'high', 'ischiotrochantericus / ischiofemoralis'),
    (r'^(CF[LB]|CFC/CFL|CFP(/CFB)?)$', 'CF', 'high', 'caudofemoralis'),
    (r'^(ADD\d|PIFM.*|PIFL.*|PIFML)$', 'ADD', 'high', 'adductor femoris / puboischiofemoralis medialis and lateralis'),
    (r'^PIT.*$', 'PIT', 'high', 'puboischiotibialis'),
    (r'^(FTE|FTI\d|FCL[AP].*|FCM.*)$', 'FLEX', 'high', 'flexor tibialis / flexor cruris'),
    (r'^(G[EILM]|GIM|IG|LG|MG)$', 'GAS', 'high', 'gastrocnemius'),
    (r'^(TA|TC|TC[ft]|TC_[ft])$', 'TA', 'medium', TA_EDL),
    (r'^(EDL.*|EHL)$', 'EDL', 'medium', TA_EDL),
    (r'^(FL|FB|FL_?[lp]?|FL_?tendon|PL|PB)$', 'FIB', 'high', 'fibularis (peroneus) longus and brevis'),
    (r'^(FDL.*|FHL.*|FP\d|FPP\d|FPD\d|FP_PD\d|DF.*)$', 'FDL', 'medium', 'long digital flexors; bird perforati grouped here'),
    (r'^PP\d?$', 'PP', 'high', 'pronator profundus'),
    (r'^FC$', 'PP', 'medium', 'fibulocalcaneus = pronator profundus of Allen et al. 2010'),
    (r'^AHD$', 'EDL', 'medium', 'adductor hallucis dorsalis = extensor hallucis longus of Allen et al. 2010'),
    (r'^EDB$', 'EDB', 'high', 'short digital extensors'),
    (r'^FDB$', 'FBS', 'high', 'short digital flexors'),
    (r'^FHB$', 'FBP', 'medium', 'flexor hallucis brevis'),
    (r'^PAt_seg$', None, 'none', 'patellar tendon segment, not a muscle'),
])
ALLIGATOR2025 = _rules([   # Iijima et al. 2025 labels, read with the remarks column of AllenEtAl2010_specimen#7.csv
    (r'^TC$', 'EDL', 'medium', 'tibialis cranialis = extensor digitorum longus of Allen et al. 2010'),
    (r'^EDL$', 'TA', 'medium', 'extensor digitorum longus = tibialis anterior of Allen et al. 2010'),
    (r'^PP$', 'IC', 'medium', 'pronator profundus = interosseus cruris of Allen et al. 2010'),
]) + ARCHOSAUR
MAMMAL = _rules([
    (r'^(GMax|GMa|GM(_\w+)?|GMAX|glmax\d?|gluteus_superficialis.*|glutbicepscran)$', 'GMAX', 'high', 'gluteus maximus (superficialis)'),
    (r'^(GMed|GMED|GMe|glutmed\w*|GMin|GMIN|GMi|glutprof\w*|glmed\d|glmin\d|GMED)$', 'IFEM', 'high', 'gluteus medius and minimus'),
    (r'^(TFL|tfl\w*|RF|rectusfem|recfem|rectus_femoris)$', 'IT', 'high', 'rectus femoris, tensor fasciae latae'),
    (r'^(VL|VM|VI|VMed|vast\w+|vaslat|vasmed|vasint|vastus.*)$', 'FMT', 'high', 'vasti'),
    (r'^(ILI|IP|IL|iliac\w*|iliacus|PMA|PMI|Ps_.*|psoas.*)$', 'PIFI', 'high', 'iliopsoas'),
    (r'^(SAR[AM]?|sartor\w*|sart|sartorius.*)$', 'PIFI', 'medium', 'sartorius, grouped with iliopsoas by the homology table'),
    (r'^(PIRI|Pir|piri|CF|FC)$', 'CF', 'high', 'piriformis / caudofemoralis / femorococcygeus'),
    (r'^(AB|AL|AM|AMP|ADM|ADDMAG|add\w+|PECT|Pec|pect|pectineus|adductor.*)$', 'ADD', 'high', 'adductors and pectineus'),
    (r'^(GRA|gracil+|grac|GA|GP|GR|gracilis)$', 'PIT', 'high', 'gracilis (GA, GP = anterior and posterior parts in rodents)'),
    (r'^(OE|QF)$', 'PIFE', 'high', 'obturator externus, quadratus femoris'),
    (r'^(OI|GEM|GI|GS)$', 'ISTR', 'high', 'obturator internus and gemelli'),
    (r'^(BFL|BFA|BFa|BFM|BFP.*|BFp|BF|bflh|biceps_femoris.*|glutbicepscalc|abductor_cruris)$', 'FLEX', 'high', 'biceps femoris long head and hamstring parts'),
    (r'^(BFS|bfsh)$', 'FLEX', 'medium', 'biceps short head; may instead match femorofibularis'),
    (r'^(SM[AP]?|smemb\w+|semimem|semimembranosus|ST[ap]?|stend\w+|semiten|semitendinosus)$', 'FLEX', 'high', 'semimembranosus, semitendinosus'),
    (r'^(LG|MG|LATGAS|MEDGAS|gastroc\w*|gaslat|gasmed|SOL|Sol|soleus|Pla|PLANT|PLANTARIS|gastrocnemius)$', 'GAS', 'high', 'triceps surae and plantaris'),
    (r'^(flxrdigsp\w+|flexor_digitorum_superficialis)$', 'GAS', 'medium', 'hind superficial digital flexor = plantaris'),
    (r'^(TA|TIBIAN|tibcran|tibant|tibialis_cranialis)$', 'TA', 'high', 'tibialis anterior'),
    (r'^(EDL.*|EHL|edl|ehl|extdilong\w+|extdigitert|extensor_digitorum_longus)$', 'EDL', 'high', 'long digital and hallux extensors'),
    (r'^(PL|PB|Per|perlong|perbrev|pertertus|PT|PDQ[AI]|extdigilat|peroneus.*|extensor_digitorum_lateralis)$', 'FIB', 'high', 'fibularis (peroneus) group; PT = peroneus tertius, PDQ = peroneus digiti quarti/quinti'),
    (r'^(POP|Pop)$', 'POP', 'high', 'popliteus'),
    (r'^(TP|tibcaud|tibpost|tibialis_caudalis)$', 'TP', 'high', 'tibialis posterior'),
    (r'^(FDL.*|FHL|fdl|fhl|ddf\w+|flexor_digitorum_profundus.*)$', 'FDL', 'high', 'long digital and hallux flexors'),
    (r'^FD$', 'FBS', 'medium', 'kangaroo rat flexor digitorum brevis'),
])
FUNCTIONAL = _rules([(r'.*', None, 'none', 'functional group (e.g. hip extensor), not one anatomical muscle')])
FROG = _rules([   # Phlyctimantis (Kassina) maculatus, names from the model's tendon list; groups from the homology table's anuran synonyms
    (r'^(II|IE)_?\w*$', 'PIFI', 'high', 'iliacus internus and externus'),
    (r'^(CR|GL)_?\w*$', 'IT', 'high', 'cruralis and gluteus magnus (triceps femoris parts)'),
    (r'^(SM|ST)_?\w*$', 'FLEX', 'high', 'semimembranosus, semitendinosus'),
    (r'^GR$', 'PIT', 'high', 'gracilis'),
    (r'^(AM|AL)_?\w*$', 'ADD', 'high', 'adductor magnus and longus'),
    (r'^SA$', 'pubotibialis', 'high', 'sartorius = pubotibialis'),
    (r'^IFB$', 'ILFB', 'high', 'iliofibularis'),
    (r'^IFM$', 'IFEM', 'high', 'iliofemoralis'),
    (r'^PY$', 'CF', 'high', 'pyriformis'),
    (r'^(OE|PE)$', 'PIFE', 'medium', 'obturator externus, pectineus'),
    (r'^PL$', 'GAS', 'medium', 'plantaris longus'),
    (r'^PER$', 'FIB', 'medium', 'peroneus'),
    (r'^TiA[BL]$', 'TA', 'high', 'tibialis anticus brevis and longus'),
    (r'^TiP$', 'TP', 'high', 'tibialis posticus'),
    (r'^(ECB|TaP|TaA)$', None, 'none', 'extensor cruris brevis, tarsalis posticus and anticus: group not settled'),
    (r'^(LD|IL|CS|CI)_?\w*$', None, 'none', 'trunk muscle'),
])

FAMILIES = dict(archosaur=ARCHOSAUR, alligator2025=ALLIGATOR2025, mammal=MAMMAL, functional=FUNCTIONAL, frog=FROG)

def base(name):
    """Strip side tags: R_, r_, _r, _R, _r_tendon, m_ prefix, trailing (2), tinamou-style lower-case l/r prefixes are handled by callers."""
    n = re.sub(r'^m_', '', name)
    n = re.sub(r'(_tendon)$', '', n)
    n = re.sub(r'(\(\d\))', '', n)
    n = re.sub(r'(^[rR]_|_[rR]$|_R\d?$|^right_|^t_left_|^t_right_)', '', n)
    return n

def record_for(family, name):
    n = base(name)
    for rx, rec, conf, note in FAMILIES[family]:
        if rx.match(n): return rec, conf, note
    return None, 'none', 'not recognised'
