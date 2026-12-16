import json, math, torch
torch.manual_seed(15)
torch.set_num_threads(1)
w = torch.randn(16, requires_grad=True)
b = torch.randn(12, 16, requires_grad=True)
u = torch.zeros(16, requires_grad=True)
opt = torch.optim.Adam([w, b, u], lr=0.01)
for i in range(5000):
    t = torch.randint(12, (512,))
    h = (12 - t) * math.pi / 24
    a, s = h.cos(), h.sin()
    x = 1.2 * (torch.randint(3, (512,)) - 1)
    x = x + 0.08 * torch.randn_like(x)
    e = torch.randn_like(x)
    z = a*x + s*e
    v = (z[:, None]*w + b[t]).relu().matmul(u)
    loss = (v - (a*e - s*x)).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
with open("net.json", "w") as f:
    json.dump([p.tolist() for p in (w, b, u)], f)
