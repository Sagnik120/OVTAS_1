"""Paper method (FAES -> balanced ASOT) with the action set in random order vs in
ground-truth order, and with randomly permuted features (paper Stage-1 ablation).
Writes nothing; prints the table in results/paper_order_analysis.md."""
import os, sys, yaml, numpy as np, dataclasses
os.environ["HF_HUB_OFFLINE"]="1"; sys.path.insert(0,'src')
from ovtas.config import load_config
from ovtas.runner import ArchitectureRunner, build_encoder
from ovtas.data.mstcn_layout import iterate_dataset, read_mapping
from ovtas.data.datasets import COMPOUND_MAPPINGS
from ovtas.metrics.standard_protocol import evaluate_dataset
from ovtas.stage1_faes import compute_faes
from ovtas.stage2_smts.asot_decoder import decode_asot
spec=yaml.safe_load(open('configs/datasets.yaml'))
base=load_config("configs/gtea/verb11_baseline.yaml")
enc=build_encoder(base)
rng=np.random.default_rng(0)
NOACT={'background','sil','action_start','action_end'}
for name,step in [('gtea',1),('50salads',1),('breakfast',8)]:
    s=spec[name]; labels=read_mapping(s['labels'])
    cfg=dataclasses.replace(base,data=dataclasses.replace(base.data,prompt_dataset="default"))
    runner=ArchitectureRunner(cfg,enc,labels)
    res={k:[] for k in ['random order','GT order','GT order + random features']}
    for k,(v,X,gt) in enumerate(iterate_dataset(s['labels'],s['features'])):
        if k%step: continue
        idx=[labels.index(g) for g in gt]
        first=list(dict.fromkeys(idx))
        S=compute_faes(X.astype(np.float64),runner._text,already_normalized=True).similarity
        Xr=X[rng.permutation(len(X))]
        Sr=compute_faes(Xr.astype(np.float64),runner._text,already_normalized=True).similarity
        for key,SS,order in [('random order',S,np.array(first)[rng.permutation(len(first))]),
                             ('GT order',S,np.array(first)),('GT order + random features',Sr,np.array(first))]:
            p=order[decode_asot(SS[:,order],config=cfg.asot).labels]
            res[key].append(([labels[i] for i in p],gt))
    for key,pairs in res.items():
        if s.get('compound_mapping'):
            mp,_=COMPOUND_MAPPINGS[s['compound_mapping']]
            pairs=[([mp.get(a,a) for a in p],[mp.get(a,a) for a in g]) for p,g in pairs]
        m=evaluate_dataset(pairs,bg_class=tuple(l for l in set(labels)|{'background'} if l.lower() in NOACT))
        print(f"{name:9s} {key:28s}"," ".join(f"{k}={m[k]:.1f}" for k in ['F1@10','F1@25','F1@50','Edit','Acc','Avg']),flush=True)
