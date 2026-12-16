import torch
import torch.nn as nn

class MyBatchNorm1d(nn.Module):
    """BatchNorm Algorithm 1 and 2 from Ioffe & Szegedy, 2015 (arXiv:1502.03167)."""
    
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        
    def forward(self, x):
        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            
            with torch.no_grad():
                m = x.shape[0]
                unbiased_var = var * m / (m - 1)
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * unbiased_var)
                
        else:
            mean = self.running_mean
            var = self.running_var
        
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta

if __name__ == "__main__":
    torch.manual_seed(0)
    n_features = 8
    my_bn = MyBatchNorm1d(n_features)
    ref_bn = nn.BatchNorm1d(n_features)
    
    ok = True
    
    my_bn.train()
    ref_bn.train()
    for step in range(5):
        x = torch.randn(64, n_features) * 3 + 2
        x_my = x.clone().requires_grad_(True)
        x_ref = x.clone().requires_grad_(True)
        
        out_my, out_ref = my_bn(x_my), ref_bn(x_ref)
        
        w = torch.randn_like(out_my)
        (out_my * w).sum().backward()
        (out_ref * w).sum().backward()
        
        checks = {
            "output": torch.allclose(out_my, out_ref, atol=1e-5),
            "grad x": torch.allclose(x_my.grad, x_ref.grad, atol=1e-5),
            "grad y": torch.allclose(my_bn.gamma.grad, ref_bn.weight.grad, atol=1e-4),
            "grad b": torch.allclose(my_bn.beta.grad, ref_bn.bias.grad, atol=1e-4),
            "run mean": torch.allclose(my_bn.running_mean, ref_bn.running_mean, atol=1e-6),
            "run var": torch.allclose(my_bn.running_var, ref_bn.running_var, atol=1e-6)
        }
        
        print(f"train step {step}:", checks)
        ok = ok & all(checks.values())
        
        my_bn.zero_grad()
        ref_bn.zero_grad()
        
        
    my_bn.eval()
    ref_bn.eval()
    with torch.no_grad():
        x = torch.randn(16, n_features) * 3 + 2
        eval_ok = torch.allclose(my_bn(x), ref_bn(x), atol=1e-5)
        single_ok = torch.allclose(my_bn(x[:1]), ref_bn(x[:1]), atol=1e-5) 
    print("eval output:", eval_ok, "| eval, batch of 1:", single_ok)
    ok = ok & (eval_ok and single_ok)
        
    print("\nALL MATCH:", ok)
        