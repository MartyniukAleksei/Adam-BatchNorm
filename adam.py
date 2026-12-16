import copy
import torch
import torch.nn as nn

class MyAdam(torch.optim.Optimizer):
    """Adam Algorithm1 from Kingma & Ba, 2014 (arXiv:1412.6980)."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)
        
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                
                state["t"] += 1
                t = state["t"]
                
                # m_t = β1·m_{t-1} + (1-β1)·g_t
                state["m"] = beta1 * state["m"] + (1 - beta1) * g
                # v_t = β2·v_{t-1} + (1-β2)·g_t²
                state["v"] = beta2 * state["v"] + (1 - beta2) * g * g
                
                # bias correction
                m_hat = state["m"] / (1 - beta1 ** t)
                v_hat = state["v"] / (1 - beta2 ** t)
                
                # θ_t = θ_{t-1} - α·m̂_t / (√v̂_t + ε)
                p -= lr * m_hat / (v_hat.sqrt() + eps)
                
class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(n_hidden, n_out)
        
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))
    
def train(model, optimizer, X, y, n_steps):
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(n_steps):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return torch.tensor(losses)

if __name__ == "__main__":
    torch.manual_seed(0)
    model_a = MLP(10, 32, 1)
    model_b = copy.deepcopy(model_a)
    
    X = torch.randn(256, 10)
    y = (X[:, 0] > 0).float().unsqueeze(1)
    
    opt_a = MyAdam(model_a.parameters(), lr=1e-3)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-3)
    
    losses_a = train(model_a, opt_a, X, y, n_steps=200)
    losses_b = train(model_b, opt_b, X, y, n_steps=200)
    
    print("loss[0], loss[-1] MyAdam:", losses_a[0].item(), losses_a[-1].item())
    print("loss[0], loss[-1] torch :", losses_b[0].item(), losses_b[-1].item())
    print("max |Δloss|", (losses_a - losses_b).abs().max().item())
    print("losses allclose:", torch.allclose(losses_a, losses_b, atol=1e-6))
    
    weights_equal = all(
        torch.allclose(pa, pb, atol=1e-6)
        for pa, pb in zip(model_a.parameters(), model_b.parameters())
    )
    
    print("weights allclose:", weights_equal)