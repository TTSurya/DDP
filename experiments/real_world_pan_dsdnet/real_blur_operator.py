from __future__ import annotations
import torch
import torch.nn.functional as F
class CPCRReplicateKernelOperator:
    """CPCR demo's 2-D convolution: same PSF orientation and replicate padding.

    CPCR calls ``F.pad(..., mode='replicate')`` followed by ``F.conv2d`` for
    kernels smaller than 41 pixels. ``adjoint`` implements the exact transpose
    of both the valid correlation and the replicate-padding map.
    """
    def __init__(self, kernel, size, device='cpu'):
        k=torch.as_tensor(kernel,dtype=torch.float32,device=device)
        if k.ndim!=2 or not torch.isfinite(k).all():
            raise ValueError('PSF must be a finite 2-D array')
        total=float(k.sum())
        if total<=0:
            raise ValueError('PSF must have positive sum')
        self.kernel=k/total
        self.size=tuple(size)
        self.pad_y=(k.shape[-2]-1)//2
        self.pad_x=(k.shape[-1]-1)//2
        self._weight=None
        h,w=self.size
        # Since the PSF is nonnegative and normalized, A*1=1. The maximum
        # column sum is ||A||_1, giving ||A||_2^2 <= ||A||_1 ||A||_inf.
        ones=torch.ones(1,1,h,w,device=device)
        col_sums=self.adjoint(ones)
        self.sigma_max_squared_upper=float(col_sums.max().cpu())
        self.sigma_max_upper=self.sigma_max_squared_upper**0.5
        # Stay strictly inside gamma < 2/L using the certified upper bound L.
        # 1.8/L is more useful than 1/L here while retaining a 10% margin.
        self.gamma=1.8/max(self.sigma_max_squared_upper,1e-12)

    def _weights(self,channels,device):
        return self.kernel.to(device).view(1,1,*self.kernel.shape).expand(channels,1,-1,-1)

    def forward(self,x):
        if x.shape[-2:]!=self.size:
            raise ValueError(f'Expected spatial size {self.size}, got {tuple(x.shape[-2:])}')
        c=x.shape[1]
        padded=F.pad(x,(self.pad_x,self.pad_x,self.pad_y,self.pad_y),mode='replicate')
        return F.conv2d(padded,self._weights(c,x.device),groups=c)

    def adjoint(self,y):
        if y.shape[-2:]!=self.size:
            raise ValueError(f'Expected spatial size {self.size}, got {tuple(y.shape[-2:])}')
        b,c,h,w=y.shape
        extended=F.conv_transpose2d(y,self._weights(c,y.device),groups=c)
        rows=torch.arange(-self.pad_y,h+self.pad_y,device=y.device).clamp(0,h-1)
        cols=torch.arange(-self.pad_x,w+self.pad_x,device=y.device).clamp(0,w-1)
        index=(rows[:,None]*w+cols[None,:]).reshape(1,1,-1).expand(b,c,-1)
        result=torch.zeros(b,c,h*w,device=y.device,dtype=y.dtype)
        result.scatter_add_(2,index,extended.reshape(b,c,-1))
        return result.reshape(b,c,h,w)
