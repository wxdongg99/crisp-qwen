import os,json
from pathlib import Path
import numpy as np, torch
from zju_full_detector import deterministic
from verify_zju_classifier import replay,resnet34,read,write,layout,normalized
root=Path(os.environ['CL'])
deterministic()
print('TF32 conv default',torch.backends.cudnn.allow_tf32,'TF32 matmul',torch.backends.cuda.matmul.allow_tf32)
rows=read(root/'inputs/test_rows.json')
names=read(root/'protocol.json')['classes']
cpu=torch.from_numpy(np.load(root/'inputs/test.npy')).float()/255.
gpu=normalized(np.load(root/'inputs/test.npy'))
truth=np.array([names.index(t['label']) for t in rows])
mask=np.array([t['split']=='holdout' for t in rows])
checks=[];errors=[]
for d in sorted((root/'runs').glob('*/*')):
 orig=np.load(d/'logits.npy')
 net=resnet34(weights=None,num_classes=4)
 net.load_state_dict(torch.load(d/'final.pt',map_location='cpu',weights_only=True),strict=True)
 cpulogits=replay(net,cpu)
 net=layout(net)
 torch.backends.cudnn.allow_tf32=True
 default=replay(net,gpu)
 torch.backends.cudnn.allow_tf32=False
 full=replay(net,gpu)
 assert np.array_equal(orig,default)
 a,b,c=[z.argmax(1) for z in (orig,full,cpulogits)]
 checks.append(dict(method=d.parent.name,seed=int(d.name),max_tf32_cpu=float(abs(orig-cpulogits).max()),
    max_fp32_cpu=float(abs(full-cpulogits).max()),tf32_cpu_changes=int((a!=c).sum()),fp32_cpu_changes=int((b!=c).sum()),
    default_hits=int((a[mask]==truth[mask]).sum()),fp32_hits=int((b[mask]==truth[mask]).sum()),cpu_hits=int((c[mask]==truth[mask]).sum())))
 for j in np.flatnonzero((a!=b)|(b!=c)):
    errors.append(dict(method=d.parent.name,seed=int(d.name),split=rows[j]['split'],id=rows[j]['key'],truth=names[truth[j]],
         default=names[a[j]],fp32=names[b[j]],cpu=names[c[j]],margin=float(np.diff(np.sort(orig[j])[-2:])[0]),
         fp32_margin=float(np.diff(np.sort(full[j])[-2:])[0])))
 print(d.parent.name,d.name,checks[-1]['tf32_cpu_changes'],checks[-1]['fp32_cpu_changes'],flush=True)
 del net
write(root/'precision_check.csv',checks)
if errors:write(root/'precision_changes.csv',errors)
print(errors)
