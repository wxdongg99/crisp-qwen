"""Validate one seed pair through the unmodified pipeline and identical batch size."""
from pathlib import Path
import json,os
import numpy as np
from PIL import Image
from diffusers import QwenImage21Pipeline
from train_zju_tokens import FabricTokens
import torch

a=Path(os.environ['A'])
r=next(r for r in json.loads((a/'data/manifest.json').read_text()) if r['split']=='val')
im=Image.open(a/'data/pairs'/r['key']/'guide.png').convert('RGBA')
arm=os.environ['ARM']
pipe=QwenImage21Pipeline.from_pretrained(os.environ['M'],torch_dtype=torch.bfloat16)
if arm=='lora':
    pipe.load_lora_weights(str(a/'adapter'))
    path=a/'qwen_control/lora'
elif arm=='tokens':
    bank=FabricTokens(pipe,a/'ti/tokens.safetensors')
    bank.label=r['label']
    path=a/'ti_control/tokens'
else: raise ValueError()
pipe.enable_model_cpu_offload()
out=pipe(prompt=r['caption'],image=im,num_inference_steps=40,output_resolution=256,
         true_cfg_scale=1.,height=256,width=256,num_images_per_prompt=2,
         generator=[torch.Generator('cuda').manual_seed(s) for s in [42000,43000]]).images
res={}
for s,x in zip([42,43],out):
    x.save(a/f'smoke/direct_{arm}_{s}.png')
    diff=np.abs(np.asarray(x,dtype='float32')-np.asarray(Image.open(path/str(s)/(r['key']+'.png'))))
    res[s]=dict(mean=float(diff.mean()),max=float(diff.max()),same=bool((diff==0).all()))
(a/f'smoke/direct_{arm}.json').write_text(json.dumps(res,indent=2))
print(res)
