import torch
from torch.nn import functional as fn

class ResizeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,kernel):
        ctx.save_for_backward(kernel)
        return fn.interpolate(x,scale_factor=2,mode='bilinear',align_corners=True)

    @staticmethod
    def backward(ctx,grad):
        (w,)=ctx.saved_tensors
        return w.T@(grad@w),None

class FixedResize(torch.nn.Module):
    def __init__(self,side):
        super().__init__()
        self.register_buffer('kernel',fn.interpolate(torch.eye(side).unsqueeze(0),size=2*side,mode='linear',align_corners=True)[0].T.contiguous(),persistent=False)
    def forward(self,x):
        assert x.shape[-1]==self.kernel.shape[1] and x.shape[-2]==self.kernel.shape[1]
        return ResizeFn.apply(x,self.kernel)

def fixed(net):
    for side,name in zip([8,16,32,64,128],['up_b','up1','up2','up3','up4']):
        assert type(getattr(net.decoder_segment,name)[0]) is torch.nn.Upsample
        getattr(net.decoder_segment,name)[0]=FixedResize(side).cuda()

def compare():
    torch.manual_seed(0)
    print('matmul allow_tf32', torch.backends.cuda.matmul.allow_tf32)
    for side in [8,16,32,64,128]:
        x=torch.randn(2,32,side,side,device='cuda',requires_grad=True)
        a=fn.interpolate(x,scale_factor=2,mode='bilinear',align_corners=True)
        b=FixedResize(side).cuda()(x)
        assert torch.equal(a,b)
        g=torch.randn_like(a)
        grad_a=torch.autograd.grad(a,x,g)[0]
        grad_b=torch.autograd.grad(b,x,g)[0]
        print(side,'delta',float((grad_a-grad_b).abs().max()),'relative',float((grad_a-grad_b).norm()/grad_a.norm()))
