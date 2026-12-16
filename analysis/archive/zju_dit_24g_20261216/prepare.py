"""Single-device precomputation for a small memory probe. Never writes to the data source."""
import os, json, hashlib, gc, resource
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from diffusers import QwenImage21Pipeline
from safetensors.torch import save_file
from zju_pairs import mark

out=Path(__file__).resolve().parent
src=Path(os.environ['B'])/'inputs'
idx=[0,144,288,432]
caption='a photo of <sks>'
cfg=json.loads((src/'views.json').read_text())
assert hashlib.file_digest(open(src/'views.npz','rb'),'sha256').hexdigest()==cfg['arrays_sha256']
rows=[cfg['rows'][i] for i in idx]
assert all(r['split']=='train' and r['view']==0 for r in rows)
assert torch.cuda.device_count()==1
data=np.load(src/'views.npz')
images=[Image.fromarray(im) for im in data['target'][idx]]
guides=[mark(im,m).convert('RGBA') for im,m in zip(images,data['mask'][idx])]
assert all(im.size==(256,256) for im in images)
torch.manual_seed(23)
torch.set_grad_enabled(False)
cfg_out=dict(training_samples=[r['key'] for r in rows],indices=idx,source=cfg['arrays_sha256'],caption=caption,model=os.environ['M'])
def measure(phase):
    torch.cuda.synchronize()
    cfg_out[phase]=dict(alloc_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,host_peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    print(phase,cfg_out[phase])
pipe=QwenImage21Pipeline.from_pretrained(os.environ['M'],transformer=None,torch_dtype=torch.bfloat16,local_files_only=True)
pipe.vae.cuda().eval()
mean = torch.tensor(pipe.vae.config.latents_mean, device='cuda').view(1,64,1,1,1)
inv = 1 / torch.tensor(pipe.vae.config.latents_std, device='cuda').view(1,64,1,1,1)
def encode(ims,sample):
    arr=torch.from_numpy(np.stack([np.asarray(im) for im in ims]))
    x=(arr.float()/127.5-1).permute(0,3,1,2).unsqueeze(2).contiguous().to('cuda',torch.bfloat16)
    d=pipe.vae.encode(x).latent_dist
    z=d.sample() if sample else d.mode()
    return pipe._pack_latents(((z-mean)*inv).bfloat16(),len(ims),64,16,16).cpu()
bank=dict(target=encode([im.convert('RGBA') for im in images],True),condition=encode(guides,False),mask=torch.from_numpy(data['coverage'][idx]))
measure('vae')
pipe.vae.cpu()
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
pipe.text_encoder.cuda().eval()
prompts=[]
pad=None
for im in guides:
    e,a,b=pipe.encode_prompt(caption,image=[im],device='cuda:0')
    assert a is None and int(b.sum())==64
    if pad is not None: assert torch.equal(pad,b.cpu())
    pad=b.cpu()
    prompts.append(e.cpu())
bank['prompt']=torch.cat(prompts)
bank['img_mask']=torch.cat([pad,pad.new_ones((1,64))],1)
measure('text_encoder')
cfg_out['tokens']=pipe.processor.tokenizer.tokenize(caption)
cfg_out['shapes']={k:list(v.shape) for k,v in bank.items()}
assert all(v.isfinite().all() for v in bank.values())
save_file({k:v.contiguous() for k,v in bank.items()},str(out/'inputs.safetensors'))
(out/'inputs.json').write_text(json.dumps(cfg_out,indent=2)+'\n')
print(cfg_out)
