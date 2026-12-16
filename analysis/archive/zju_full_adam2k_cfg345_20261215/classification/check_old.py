from pathlib import Path
from types import SimpleNamespace
import os,json
import numpy as np,torch
from torch.utils.data import DataLoader
from torchvision.models import resnet34,ResNet34_Weights
from unet_utils.data_loader import MVTec_classification_train,MVTec_classification_test
from zju_cls_engine import pretrained,init_model,model_hash
from zju_classification import class_order
q=Path(os.environ['CL'])
p=json.loads((q/'protocol.json').read_text())
test=torch.from_numpy(np.load(q/'inputs/test.npy')).permute(0,3,1,2).float()/255.
s=SimpleNamespace(mvtec_path=os.path.join(os.environ['Z'],'data'),dataset_name='mvtec',anomaly_type=','.join(p['classes']))
d=MVTec_classification_test(s,'fabric',p['classes'])
print('legacy test count',len(d))
assert len(d)==48
for i,(x,y) in enumerate([d[i] for i in range(48)]):
 assert torch.equal(x,test[i]) and y==i//12
for c in [3,4,5]:
 s.generated_data_path=str(q.parent/f'sets/cfg-{c}')
 z=MVTec_classification_train(s,'fabric')
 data=np.load(q/'inputs'/f'cfg-{c}.npy')
 assert len(z)==10000 and z.repeat==5 and z.return_anomaly_names()==p['classes']
 for i in range(2000):
  x,k=z[i]
  assert torch.equal(x,torch.from_numpy(data[i]).permute(2,0,1).float()/255.) and k==i//500
 print(c,'all 2000 rows match',flush=True)
payload={}
for seed in p['seeds']:
 torch.manual_seed(seed)
 model=resnet34(weights=ResNet34_Weights.IMAGENET1K_V1);model.fc=torch.nn.Linear(model.fc.in_features,4)
 refhash=model_hash(model)
 old=DataLoader(range(10000),batch_size=8,shuffle=True,num_workers=1)
 ref=torch.stack([torch.stack(list(old))%2000 for _ in range(2)])
 model=init_model(pretrained(q),seed)
 assert model_hash(model)==refhash
 idx=class_order(2000,5,8,40)
 assert torch.equal(idx[:2],ref)
 print('init, order',seed,refhash[:14],flush=True)
 payload[str(seed)]=refhash
(q/'legacy_check.json').write_text(json.dumps(payload,indent=2))
