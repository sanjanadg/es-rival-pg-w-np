#!/usr/bin/env python3
"""
Phase diagram replicating Fig. 5 from:
  "Dimension Is Free, Horizon Is Not: When Evolution Strategies Rival Policy
   Gradients for LLM Fine-Tuning"

plus NP / ANP from:
  "Node Perturbation Can Effectively Train Multi-Layer Neural Networks"
  (Dalm et al., arXiv:2310.00965)

Protocol (aligned with the source paper):
  * MATCHED BUDGET: every method gets exactly `epochs` update steps with the
    same population/sample size G (=> identical rollout budget). No
    patience-based early stopping — PG's Var ∝ T only shows up under a fixed
    budget. (We do stop early if held-out reward hits 1.0, which can only
    make a method look better, never worse.)
  * SHARED REWARD CHANNEL: all methods score candidates with SAMPLED tokens
    from the softmax policy (outcome-only reward = fraction of k core
    positions correct). Previously ES/NP got deterministic argmax reward
    while PG sampled — a hidden advantage for ES that made ES beat PG even
    at F=0, which the paper says cannot happen.
  * ES uses rank shaping (Salimans et al. 2017), antithetic sampling.
  * Held-out eval for ALL methods: argmax accuracy on core positions.
  * Best-over-hyperparameters per cell per method (sigma_list x eta_list).

Methods:
  ES  : logit_t = A_t @ (θ + σε)      — correlated noise in θ-space,
        fitness only needs the k core positions => cost independent of T.
  PG  : RLOO/REINFORCE — samples tokens at ALL T positions, score summed
        over all T, reward from core only => filler adds Var ∝ T.
  NP  : logit_t = A_t @ θ + ε_t       — independent activation-space noise
        at ALL T positions; scale = η δL / σ²   (Dalm et al. Eq. 5, adapted
        to θ by the chain rule Δθ = Σ_t A_tᵀ ε_t).
  ANP : same noise; scale = η N δL / ||δa||², N = T·V (Dalm et al. Eq. 6).

NOTE on DANP: in this testbed the learnable θ occupies the layer-INPUT slot
(logits_t = A_t θ with A_t fixed), so Algorithm 1's trainable decorrelation
of layer inputs has no analog — and the lift A is i.i.d. Gaussian, i.e.
already white. What we previously called "danp" is therefore ANP; "danp" is
kept as a CLI alias.
"""

import argparse, math, os, json
import numpy as np
import torch
import torch.nn.functional as TF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Problem setup
# ---------------------------------------------------------------------------

def make_problem(D, k, F, V, seed=0):
    rng = np.random.default_rng(seed)
    T = k + F
    A_np = rng.standard_normal((T, V, D)).astype(np.float32) / math.sqrt(D)
    A = torch.tensor(A_np, device=DEV)                 # [T, V, D]
    tgt = torch.tensor(rng.integers(0, V, size=k), dtype=torch.long, device=DEV)
    return A, tgt


def eval_reward(theta, A, tgt, k):
    """Held-out reward: argmax accuracy on core positions (all methods)."""
    with torch.no_grad():
        logits = A[:k] @ theta                          # [k, V]
        return (logits.argmax(-1) == tgt).float().mean().item()


def sample_core_reward(core_logits, tgt):
    """
    Sampled outcome reward, shared channel for every method.
    core_logits: [..., k, V]  ->  returns [...] fraction correct.
    """
    with torch.no_grad():
        probs = TF.softmax(core_logits, -1)
        flat = probs.reshape(-1, probs.shape[-1])
        tokens = torch.multinomial(flat, 1).squeeze(-1).reshape(probs.shape[:-1])
        return (tokens == tgt).float().mean(-1)         # mean over k


# ---------------------------------------------------------------------------
# Methods (all vectorized over the population G)
# ---------------------------------------------------------------------------

def es_step(theta, A, tgt, k, G, sigma, eta):
    """Antithetic ES, rank-shaped fitness, sampled reward on core positions."""
    D = theta.shape[0]
    half = G // 2
    eps = torch.randn(half, D, device=DEV)
    eps = torch.cat([eps, -eps], 0)                     # [G, D]

    A_core = A[:k]                                      # [k, V, D]
    base = A_core @ theta                               # [k, V]
    delta = torch.einsum("kvd,gd->gkv", A_core, eps)    # [G, k, V]
    fitness = sample_core_reward(base + sigma * delta, tgt)   # [G]

    # Rank shaping: centered ranks in [-0.5, 0.5]
    ranks = torch.argsort(torch.argsort(fitness)).float()
    u = ranks / (G - 1) - 0.5
    grad = (u.unsqueeze(1) * eps).mean(0) / sigma       # [D]
    return theta + eta * grad


def pg_step(theta, A, tgt, k, G, eta):
    """RLOO over ALL T positions; reward from core only (outcome-only)."""
    D = theta.shape[0]
    T, V, _ = A.shape
    with torch.no_grad():
        logits = A @ theta                              # [T, V]
        probs = TF.softmax(logits, -1)                  # [T, V]
        tokens = torch.multinomial(probs, G, replacement=True).T  # [G, T]
        R = (tokens[:, :k] == tgt).float().mean(-1)     # [G]

        one_hot = TF.one_hot(tokens, V).float()         # [G, T, V]
        score = one_hot - probs.unsqueeze(0)            # [G, T, V]
        grads = torch.einsum("gtv,tvd->gd", score, A)   # [G, D]

        baseline = (R.sum() - R) / (G - 1)              # RLOO
        adv = R - baseline
        total = (adv.unsqueeze(1) * grads).mean(0)      # [D]
    return theta + eta * total


def np_anp_step(theta, A, tgt, k, G, sigma, eta, anp=False):
    """
    NP / ANP: independent activation-space noise ε_t at ALL T positions.
      NP  : scale = η δL / σ²                  (Eq. 5)
      ANP : scale = η N δL / ||δa||², N = T·V  (Eq. 6; δa = ε here since the
            policy is a single linear map, so ANP == INP in this limit)
    Chain rule to parameters: Δθ = Σ_t A_tᵀ ε_t.
    Clean and noisy rewards both use the sampled channel.
    """
    D = theta.shape[0]
    T, V, _ = A.shape
    with torch.no_grad():
        logits = A @ theta                              # [T, V]
        R_clean = sample_core_reward(logits[:k], tgt).item()

        eps = torch.randn(G, T, V, device=DEV) * sigma  # [G, T, V]
        R_noisy = sample_core_reward(logits[:k].unsqueeze(0) + eps[:, :k], tgt)  # [G]
        delta_L = -(R_noisy - R_clean)                  # [G]  (loss = -reward)

        if anp:
            norm_sq = eps.reshape(G, -1).pow(2).sum(-1).clamp_min(1e-30)  # [G]
            scale = (T * V) * delta_L / norm_sq         # [G]
        else:
            scale = delta_L / sigma ** 2                # [G]

        grads = torch.einsum("gtv,tvd->gd", eps, A)     # [G, D]
        update = (scale.unsqueeze(1) * grads).mean(0)   # [D]
    return theta - eta * update


# ---------------------------------------------------------------------------
# Training loop — fixed budget
# ---------------------------------------------------------------------------

def train(method, D, k, F, V, G, sigma, eta, epochs, seed, eval_every=10):
    """
    Fixed-budget training: exactly `epochs` steps of G rollouts each
    (early exit only when held-out reward reaches 1.0).
    Returns final held-out (argmax) reward.
    """
    torch.manual_seed(seed)
    A, tgt = make_problem(D, k, F, V, seed=seed)
    theta = torch.randn(D, device=DEV) * 0.01

    for ep in range(epochs):
        if method == "es":
            theta = es_step(theta, A, tgt, k, G, sigma, eta)
        elif method == "pg":
            theta = pg_step(theta, A, tgt, k, G, eta)
        elif method == "np":
            theta = np_anp_step(theta, A, tgt, k, G, sigma, eta, anp=False)
        elif method == "anp":
            theta = np_anp_step(theta, A, tgt, k, G, sigma, eta, anp=True)
        else:
            raise ValueError(method)

        if ep % eval_every == 0 and eval_reward(theta, A, tgt, k) >= 1.0:
            break

    return eval_reward(theta, A, tgt, k)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def run_grid(D, k_list, F_list, V, G, sigma_list, eta_list, epochs, n_seeds, methods):
    """Best mean held-out reward over (sigma, eta) per cell per method
    (paper's best-over-hyperparameters protocol). PG sweeps eta only."""
    results = {m: np.zeros((len(k_list), len(F_list))) for m in methods}

    def combos(m):
        if m == "pg":
            return [(None, eta) for eta in eta_list]
        return [(s, eta) for s in sigma_list for eta in eta_list]

    total = sum(len(combos(m)) for m in methods) * len(k_list) * len(F_list) * n_seeds
    done = 0
    for i, k in enumerate(k_list):
        for j, F in enumerate(F_list):
            for m in methods:
                best_mean = -1.0
                for sigma, eta in combos(m):
                    vals = []
                    for seed in range(n_seeds):
                        r = train(m, D, k, F, V, G, sigma, eta, epochs, seed)
                        vals.append(r)
                        done += 1
                        print(f"  [{done}/{total}] k={k} F={F} {m} sigma={sigma} "
                              f"eta={eta} seed={seed} r={r:.3f}", flush=True)
                    best_mean = max(best_mean, float(np.mean(vals)))
                results[m][i, j] = best_mean
    return results


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_phase(results, k_list, F_list, out_path):
    """Panels: gap vs PG for each non-PG method (blue = method wins)."""
    comparisons = [(m, f"{m.upper()} − PG")
                   for m in ["es", "np", "anp"] if m in results]

    fig, axes = plt.subplots(1, len(comparisons),
                             figsize=(5.5 * len(comparisons), 5), squeeze=False)
    axes = axes[0]

    for ax, (mkey, title) in zip(axes, comparisons):
        gap = results[mkey] - results["pg"]
        vmax = max(abs(gap).max(), 0.05)
        im = ax.imshow(gap, origin="lower", aspect="auto",
                       cmap="RdBu", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(F_list)))
        ax.set_xticklabels([f"{F}" if F < 1000 else f"{F/1000:.0f}k" for F in F_list],
                           fontsize=8)
        ax.set_yticks(range(len(k_list)))
        ax.set_yticklabels(k_list)
        ax.set_xlabel("filler F  (Teff = k+F)", color="red", fontweight="bold")
        ax.set_ylabel("core positions k  (Deff ↑)", color="blue", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        plt.colorbar(im, ax=ax, label="gap (method − PG)")

    fig.suptitle("Phase diagram, matched budget: trained held-out reward gap "
                 "(blue = method wins, red = PG wins)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--D",      type=int,   default=256)
    p.add_argument("--V",      type=int,   default=5)
    p.add_argument("--G",      type=int,   default=64)
    p.add_argument("--sigma_list", default="0.1,0.3",
                   help="Comma-separated sigmas; swept jointly with eta_list (except PG)")
    p.add_argument("--eta_list", default="0.01,0.05,0.2",
                   help="Comma-separated learning rates; best per cell/method is kept")
    p.add_argument("--methods", default="es,pg,np,anp")
    p.add_argument("--epochs", type=int,   default=300,
                   help="FIXED update budget per run (matched across methods)")
    p.add_argument("--seeds",  type=int,   default=3)
    p.add_argument("--k_list", default="1,2,4,8,16,32")
    p.add_argument("--F_list", default="0,256,1024,2048,8192,32768,65536")
    p.add_argument("--out",    default="results")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    k_list = [int(x) for x in args.k_list.split(",")]
    F_list = [int(x) for x in args.F_list.split(",")]
    eta_list = [float(x) for x in args.eta_list.split(",")]
    sigma_list = [float(x) for x in args.sigma_list.split(",")]
    methods = [("anp" if m == "danp" else m) for m in args.methods.split(",")]

    print(f"Grid: k={k_list}, F={F_list}")
    print(f"D={args.D}, V={args.V}, G={args.G}, σ∈{sigma_list}, η∈{eta_list}, "
          f"methods={methods}, FIXED budget={args.epochs} steps, seeds={args.seeds}")

    results = run_grid(args.D, k_list, F_list, args.V, args.G, sigma_list,
                       eta_list, args.epochs, args.seeds, methods=methods)

    json_path = os.path.join(args.out, f"phase_D{args.D}_V{args.V}.json")
    json_data = {m: results[m].tolist() for m in results}
    json_data["k_list"] = k_list
    json_data["F_list"] = F_list
    json_data["config"] = vars(args)
    with open(json_path, "w") as f:
        json.dump(json_data, f)
    print(f"Saved {json_path}")

    for m in [m for m in ["es", "np", "anp"] if m in results]:
        gap = results[m] - results["pg"]
        print(f"\n{m.upper()} − PG gap (positive = {m.upper()} wins):")
        print("k\\F  " + "  ".join(f"F={F:5d}" for F in F_list))
        for i, k in enumerate(k_list):
            print(f"k={k:2d}  " + "  ".join(f"{gap[i,j]:+.3f}" for j in range(len(F_list))))

    out_path = os.path.join(args.out, f"phase_D{args.D}_V{args.V}.png")
    plot_phase(results, k_list, F_list, out_path)


if __name__ == "__main__":
    main()
