"""Single training run: one-step policy gradient (REINFORCE) with a learned CTDE critic baseline."""
from __future__ import annotations

import numpy as np
import torch

from lq_env import Problem
from analytic import optimal_central
from policies import build_policy, parse_method, Critic

torch.set_num_threads(1)
D = 20
EVAL_N = 4096
BATCH = 512
SIGMA_R = 1.0


def _eval_set():
    g = torch.Generator().manual_seed(12345)
    return torch.randn(EVAL_N, D, generator=g)


def run_job(cfg):
    """cfg: method, kappa, seed, iters, lr, fault(bool). returns dict(rows, fault_rows)."""
    method, kappa, seed = cfg["method"], cfg["kappa"], cfg["seed"]
    iters, lr = cfg["iters"], cfg.get("lr", 1e-3)
    torch.manual_seed(seed)
    np.random.seed(seed)
    prob = Problem(kappa)
    kind, topo, k = parse_method(method)
    pol = build_policy(method)
    central = kind.startswith("central")
    critic = Critic(D, 1 if central else prob.N)
    opt_a = torch.optim.Adam(pol.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)

    s_eval = _eval_set()
    Kstar = torch.tensor(optimal_central(kappa, D), dtype=torch.float32)
    with torch.no_grad():
        f_star = prob.cost(s_eval, s_eval @ Kstar.T).mean().item()
        f0 = prob.cost(s_eval, torch.zeros_like(s_eval)).mean().item()

    def evaluate(s_obs=None):
        with torch.no_grad():
            a = pol(s_eval if s_obs is None else s_obs)
            f = prob.cost(s_eval, a).mean().item()
        return f, (f - f_star) / (f0 - f_star)

    every = max(1, iters // 30)
    ckpts = {0, iters, int(round(iters / 6)), int(round(iters / 2))}
    rows = []

    def log(it):
        f, rg = evaluate()
        rows.append(dict(method=method, kappa=kappa, k=k, seed=seed, iter=it,
                         samples=it * BATCH, regret=rg, f=f))

    log(0)
    for it in range(1, iters + 1):
        s = torch.randn(BATCH, D)
        mean = pol(s)
        std = pol.log_std.clamp(-3, 1).exp()
        dist = torch.distributions.Normal(mean, std)
        a = (mean + std * torch.randn_like(mean)).detach()
        eps = SIGMA_R * torch.randn(BATCH)
        total, per = prob.rewards(s, a, eps)
        logp = dist.log_prob(a)  # (B,D)
        v = critic(s)
        if central:
            r = total[:, None]
            adv = (r - v).detach()
            adv = (adv - adv.mean(0)) / (adv.std(0) + 1e-8)
            loss_a = -(adv[:, 0] * logp.sum(1)).mean()
        else:
            r = per
            adv = (r - v).detach()
            adv = (adv - adv.mean(0)) / (adv.std(0) + 1e-8)
            lp_agent = torch.stack([logp[:, prob.off[i]:prob.off[i + 1]].sum(1) for i in range(prob.N)], 1)
            loss_a = -(adv * lp_agent).sum(1).mean()
        loss_c = ((v - r) ** 2).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()
        if it % every == 0 or it in ckpts:
            log(it)
    fault_rows = []
    if cfg.get("fault"):
        f_ok, _ = evaluate()
        for j in range(prob.N):
            s_f = s_eval.clone()
            s_f[:, prob.off[j]:prob.off[j + 1]] = 0.0
            f_bad, _ = evaluate(s_f)
            fault_rows.append(dict(method=method, kappa=kappa, seed=seed, agent=prob.names[j],
                                   f_ok=f_ok, f_fault=f_bad, delta=f_bad - f_ok))
    return dict(rows=rows, fault_rows=fault_rows)


if __name__ == "__main__":
    import time
    for m in ["central_big", "dec_none", "dec_anat_k2"]:
        t = time.time()
        out = run_job(dict(method=m, kappa=0.1, seed=0, iters=300, fault=True))
        print(m, "final regret %.4f" % out["rows"][-1]["regret"], "time %.1fs" % (time.time() - t))
