"""Paired prompt-only inference probe on fixed ZJU validation latents, no training."""
from pathlib import Path
import json,os,csv,hashlib,gc
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from diffusers import QwenImage21Pipeline,FlowMatchEulerDiscreteScheduler
from zju_pairs import mark
from zju_flow import model_with_lora,FlowStep
from zju_lfp import digest
out=Path(__file__).parent
root=Path(os.environ['B'])
model=os.environ['M']
read=lambda p:json.loads(p.read_text())
args=read(root/'global/config.json')
d=root/'global/step-02000'
receipt=read(d/'validation.json')
idxs=args['validation_indices']
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory=False
torch.manual_seed(args['seed'])
meta=read(root/'inputs/views.json')
rows=[(i,r) for i,r in enumerate(meta['rows']) if r['split']=='val']
assert len(rows)==12 and all(7<=int(r['key'][-3:])<=9 for i,r in rows)
assert digest(root/'features.safetensors')==args['cache_sha']
assert digest(d/'state.pt')==receipt['state_sha']
cache=load_file(root/'features.safetensors')
z=np.load(root/'inputs/views.npz')
assert digest(root/'inputs/views.npz')==meta['arrays_sha256']
x,m=z['target'],z['mask']
encoding={}
with torch.no_grad():
    pipe=QwenImage21Pipeline.from_pretrained(model,transformer=None,vae=None,torch_dtype=torch.bfloat16)
    pipe.text_encoder.to('cuda:0').eval()
    tok=pipe.processor.tokenizer
    ids=tok.encode('a photo of <sks>',add_special_tokens=False)
    print('actual processor',ids,tok.convert_ids_to_tokens(ids),tok.get_vocab().get('<sks>'))
    for i,r in rows:
        label=r['key'].split('_')[0]
        im=mark(Image.fromarray(x[i]),m[i]).convert('RGBA')
        prompts=dict(original=r['caption'],sks='a photo of <sks>',fabric='a photo of fabric',empty='')
        for name,caption in prompts.items():
            e,attn,pad=pipe.encode_prompt(caption,image=[im],device='cuda:0')
            assert attn is None and int(pad.sum())==64
            if name=='original':
                assert torch.equal(cache['prompt'][i:i+1],e.cpu())
            mask=torch.cat((pad,pad.new_ones((1,64))),1)
            encoding[i,name]=(caption,e.cpu(),mask.cpu())
    del pipe,e,pad,mask
    gc.collect();torch.cuda.empty_cache()
    sched=FlowMatchEulerDiscreteScheduler.from_pretrained(model,subfolder='scheduler')
    times=sched.timesteps.cuda()/1000
    sigmas=sched.sigmas.to('cuda',torch.bfloat16)
    net,params=model_with_lora(model)
    net.eval()
    trainable=torch.load(d/'state.pt',map_location='cpu',weights_only=True)['trainable']
    assert trainable.keys()==params.keys()
    for k,p in params.items():p.copy_(trainable[k])
    step=FlowStep(net,cache,'global')
    generator=torch.Generator('cuda')
    reference={(r['key'],r['index']):r for r in receipt['metrics']['records']}
    vals=[]
    for j,(i,row) in enumerate(rows):
        cond,target,region=(cache[k][i:i+1].cuda() for k in ['condition','target','mask'])
        for num,t in enumerate(idxs*5):
            seed=700000+4*j+num if num<4 else 930000+1000*(num//4)+j*4+num%4
            noise=torch.randn((1,64,256),device='cuda',dtype=torch.bfloat16,generator=generator.manual_seed(seed)).transpose(1,2)
            for name in prompts:
                caption,e,mask=encoding[i,name]
                step.img_mask=mask.cuda()
                _,global_mse,fg,bg=step.compute([cond,target,e.cuda(),region,noise,times[t:t+1],sigmas[t:t+1]],reference=True).tolist()
                if name=='original' and num<4:
                    gold=reference[row['key'],t]
                    assert max(abs(a-gold[k]) for k,a in [('global',global_mse),('foreground',fg),('background',bg)])<1e-6
                vals.append(dict(key=row['key'],t_index=t,seed=seed,prompt=name,caption=caption,vlm_length=e.shape[1],mse=global_mse,fg=fg,bg=bg))
        print(j+1,row['key'],flush=True)
    with (out/'repeat.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(vals[0]))
        w.writeheader();w.writerows(vals)
    assert len(vals)==960
    print('checked',len(vals),flush=True)
