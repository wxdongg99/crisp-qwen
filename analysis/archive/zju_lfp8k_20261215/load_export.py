from diffusers import QwenImage21Pipeline
from peft import get_peft_model_state_dict
from safetensors.torch import load_file
import json,os,torch,sys
from pathlib import Path
root=Path(os.environ['B'])
p=QwenImage21Pipeline.from_pretrained(os.environ['M'],torch_dtype=torch.bfloat16,text_encoder=None)
results={}
step=int(sys.argv[1])
for name in ('lfp','global'):
 d=root/name/f'step-{step:05}'
 p.load_lora_weights(str(d),adapter_name=name)
 p.set_adapters(name)
 assert p.get_active_adapters()==[name]
 weights=load_file(d/'pytorch_lora_weights.safetensors')
 params=get_peft_model_state_dict(p.transformer,adapter_name=name)
 assert len(params)==len(weights)==256
 for k,v in params.items():
  assert torch.equal(v.bfloat16(),weights['transformer.'+k])
 results[name]=dict(step=step,tensors=len(params),params=sum(t.numel() for t in params.values()),exact=True)
 p.unload_lora_weights()
print(results)
(root/f'loaded-{step}.json').write_text(json.dumps(results,indent=2))
