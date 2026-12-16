import torch
torch.manual_seed(23)
for shape in [(8,4096),(4096,8)]:
 m=torch.randn(128,*shape,device='cuda').bfloat16()
 if m.size(1)>m.size(2):m=m.transpose(1,2)
 one=torch.stack([x.norm() for x in m])
 many=torch.linalg.vector_norm(m,dim=(1,2))
 print(shape,'norm delta count',int((one!=many).sum()))
 x=m/many[:,None,None]
 for i in range(2):
  gram=torch.bmm(x,x.transpose(1,2))
  ref=torch.stack([t@t.T for t in x])
  print(i,'xx',x.stride(),(gram!=ref).flatten(1).sum(1).max().item())
  b=torch.baddbmm(gram,gram,gram,beta=-4.775,alpha=2.0315)
  b0=torch.stack([torch.addmm(t,t,t,beta=-4.775,alpha=2.0315) for t in gram])
  print(i,'b',(b!=b0).flatten(1).sum(1).max().item())
  y=torch.baddbmm(x,b,x,beta=3.4445)
  y0=torch.stack([torch.addmm(t,bt,t,beta=3.4445) for t,bt in zip(x,b)])
  print(i,'y',y.stride(),(y!=y0).flatten(1).sum(1).max().item())
  x=y
