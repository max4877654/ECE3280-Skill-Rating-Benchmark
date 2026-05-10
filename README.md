# A Benchmark Framework for Skill Rating Mechanisms in 1v1 Competitive Games

**ECE3280: Networks — Technology, Economics and Society**  
School of Science and Engineering, The Chinese University of Hong Kong, Shenzhen

## Team Members

| Name | Role |
|------|------|
| Fu Yile | Scenario design & tuning & visualization |
| Xu Haimin(Leader) | Team Lead, Distribution modeling & metric design |
| Yan Zheng | Coordination & report & integration |
| Zhao Wenbo | Benchmark framework & MMR variants |

---

## 1. Project Overview

This project presents a **configurable benchmark framework** that systematically evaluates four skill rating mechanisms under a controlled 1v1 competitive environment. We simulate **10,000 players** across **1,000,000 matches** (500,000 per season across two seasons) to measure convergence speed, ranking accuracy, and win-rate ecosystem health.

### Four Rating Mechanisms Under Test

| Mechanism | Matching Strategy | Rating Update | Key Feature |
|-----------|-------------------|---------------|-------------|
| **Random** | Uniform random | Fixed gain ±20 | Baseline (no intelligence) |
| **Elo** | Gaussian-weighted by score | Standard Elo (K=32) | Industry standard |
| **MMR** | Gaussian-weighted by hidden MMR | Dual-track (MMR + visible score) | Hidden/visible separation |
| **MMRv2** | Gaussian-weighted by virtual MMR | Dynamic K-factor + streak bonus | Our proposed enhancement |

### MMRv2: Three Active Interventions

1. **Virtual MMR Matching**: `v_mmr = mmr + (WR - 0.5) × 500` — compensates for win-rate bias in matchmaking
2. **Dynamic K-Factor**: `K' = K × (1 + max{0, (0.5 - WR) × 0.8})` — adaptive update magnitude based on player suffering
3. **Win Streak Bonus**: 3 consecutive wins → +1% visible score reward

---

## 2. Repository Structure

```
.
├── README.md                     # This file
├── .gitignore                    # Ignore runtime-generated files
│
├── generate_user.py              # Player generation (truncated normal distribution)
├── run_season1_v1.2.py           # Season 1 benchmark engine (500K matches × 4 mechanisms)
├── season_reset_S1-S2.py         # Season transition: skill growth + soft reset
├── run_season2_v1.2.py           # Season 2 benchmark engine (500K matches × 4 mechanisms)
│
├── season_1_end/                 # Delivered: Season 1 results (500K matches)
│   ├── S1_benchmark_report.md    # Full benchmark report with metrics + win-rate ecology
│   ├── convergence_plot.png      # Convergence curves (Spearman ρ, ValMSE, RankMSE)
│   ├── Elo_season_1_end.csv      # Final player states per mechanism
│   ├── MMR_season_1_end.csv
│   ├── MMRv2_season_1_end.csv
│   ├── Random_season_1_end.csv
│   └── snapshots/                # Distribution, scatter, and win-rate plots
│       ├── compare_Elo.png
│       ├── compare_MMR.png
│       ├── compare_MMRv2.png
│       └── compare_Random.png
│
└── season_2_end/                 # Delivered: Season 2 results (500K matches)
    ├── S2_benchmark_report.md    # Full benchmark report with metrics + win-rate ecology
    ├── convergence_plot.png      # Convergence curves (Spearman ρ, ValMSE, RankMSE)
    ├── Elo_season_2_end.csv      # Final player states per mechanism
    ├── MMR_season_2_end.csv
    ├── MMRv2_season_2_end.csv
    ├── Random_season_2_end.csv
    └── snapshots/                # Distribution, scatter, and win-rate plots
        ├── compare_Elo.png
        ├── compare_MMR.png
        ├── compare_MMRv2.png
        └── compare_Random.png
```

---

## 3. Quick Start

### Prerequisites

```bash
pip install pandas numpy scipy matplotlib tabulate
```

### Run the Full Pipeline

```bash
# Step 1: Generate 10,000 players
python generate_user.py

# Step 2: Run Season 1 (500K matches × 4 mechanisms)
python run_season1_v1.2.py

# Step 3: Season reset — skill growth + normalization + soft reset
python season_reset_S1-S2.py

# Step 4: Run Season 2 (500K matches × 4 mechanisms)
python run_season2_v1.2.py
```

**Total runtime**: ~15-30 minutes depending on hardware (dominated by match simulation loops).

**Runtime-generated files** (excluded from delivery): The pipeline produces intermediate datasets at `result/*.csv` (Step 1) and `season_2_input/*.csv` (Step 3). These are recreated on each run and are not included in the repository — only the final `season_1_end/` and `season_2_end/` results are delivered.

---

## 4. Simulation Pipeline

### Step 1: Player Generation (`generate_user.py`)

- **Distribution**: Truncated Normal `N(μ=50, σ=15)` clipped to `[30, 100]`
- **Count**: 10,000 players
- **Initial state**: All players start at score=1000, MMR=1000

### Step 2: Match Simulation (`run_season*.py`)

Each match follows a 5-step pipeline:

```
1. Active Pool Selection  → probabilistic activity (match_prob ∈ [0.1, 1.0])
2. Pairing                 → random or Gaussian-weighted by score/MMR/v_mmr
3. Win/Loss Determination  → sigmoid of true_skill difference
4. Rating Update           → mechanism-specific update formula
5. Convergence Check       → triple-threshold: Spearman≥0.90 ∧ ValMSE≤0.10 ∧ RankMSE≤0.05
```

### Step 3: Season Reset (`season_reset_S1-S2.py`)

```
Skill Growth:    skill_new = skill_old + log10(matches+1) × win_rate × 3.0
Normalization:   skill ← min-max scaled to [30, 100]
Soft Reset:      score_new = 1000 + 0.1 × score_old
                 MMR_new = 1000 + 0.1 × MMR_old
```

---

## 5. Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `TOTAL_MATCH_LIMIT` | 500,000 | Matches per season |
| `TARGET_CORR` | 0.90 | Spearman convergence threshold |
| `TARGET_MSE` | 0.10 | Normalized value MSE threshold |
| `TARGET_RANK_MSE` | 0.05 | Rank percentile MSE threshold |
| `K_FACTOR` | 32 | Elo K-factor (fixed) |
| `ELO_BASE` | 400 | Elo scale divisor |
| `BIAS_STRENGTH` | 500 | Virtual MMR compensation coefficient |
| `K_COMPENSATION` | 0.8 | Dynamic K sensitivity |
| `TENSION` | 0.1 | MMR-to-score propagation rate |
| `HISTORY_WINDOW` | 10 | Matches for activity estimation |

---

## 6. Results Summary

### Season 1 Convergence & Fairness

| Mechanism | Convergence | Spearman ρ | Healthy Players (40-60% WR) | Crushing (>60%) | Suffering (<40%) |
|-----------|-------------|------------|------------------------------|-----------------|------------------|
| Random | 105,000 | 0.940 | 29.53% | 12.32% | 58.15% |
| Elo | 111,000 | **0.954** | 84.95% | 1.23% | 13.82% |
| MMR | 136,000 | 0.945 | 84.53% | 1.30% | 14.17% |
| MMRv2 | 222,000 | 0.935 | **89.25%** | **0.74%** | **10.01%** |

### Season 2 Convergence (After Soft Reset + Skill Growth)

| Mechanism | S2 Convergence | vs S1 Change | S2 Healthy Players |
|-----------|---------------|--------------|-------------------|
| Random | 96,000 | −8.6% | 26.69% |
| Elo | 86,000 | −22.5% | 83.96% |
| MMR | 122,000 | −10.3% | 83.67% |
| MMRv2 | **134,000** | **−39.6%** | **87.77%** |

**Season Reset Effect**: Soft reset breaks ranking stagnation and accelerates reconvergence. MMRv2 benefits most (39.6% faster), while Random benefits least (8.6%), suggesting that active-intervention mechanisms recover more effectively from population shocks.

### Key Findings

1. **Fairness-Speed Trade-off**: MMRv2 achieves best fairness (89.3% healthy) but converges slowest (222K). Elo offers optimal balance (85.0% healthy at 111K).
2. **Matching > Updating**: Elo's Gaussian-weighted matching raises healthy-player ratio by 55.4 percentage points over Random, despite similar update logic.
3. **Dynamic K Cost**: MMRv2 reduces suffering players by 4.2 pp vs MMR, but delays convergence by 63%.
4. **Simplicity Wins in 1v1**: MMR's dual-track system underperforms single-track Elo on all metrics.
5. **Season Reset Effect**: Soft reset + skill growth between seasons accelerates reconvergence by ~20% on average (8.6%–39.6% across mechanisms, with MMRv2 benefiting most at 39.6%).

---

## 7. Evaluation Metrics

| Metric | Formula | Purpose |
|--------|---------|---------|
| **Spearman's ρ** | `corr(rank(true_skill), rank(score))` | Rank-order accuracy |
| **Normalized Value MSE** | `mean((norm_skill - norm_score)²)` | Absolute rating fidelity |
| **Rank Percentile MSE** | `mean((pct_rank_skill - pct_rank_score)²)` | Relative position accuracy |
| **Win-Rate Ecology** | `% players with 40% ≤ WR ≤ 60%` | Long-term match health |

---

## 8. `.gitignore`

The following files are generated at runtime and should not be committed:

```gitignore
# Runtime-generated intermediate datasets
result/
season_2_input/

# Python cache
__pycache__/
*.pyc

# OS files
.DS_Store
Thumbs.db
```

---

## 10. Extending the Framework

The benchmark is designed for modularity:

**Add a new mechanism**: Implement the 5-step pipeline interface (active pool → pairing → win/loss → update → convergence check).

**Change skill distribution**: Replace `truncnorm.rvs()` in `generate_user.py` with power-law, log-normal, or custom empirical distributions.

**Modify convergence thresholds**: Adjust `TARGET_CORR`, `TARGET_MSE`, `TARGET_RANK_MSE` in the benchmark scripts.

**Add team modes**: Extend pairing logic to 5v5 with skill aggregation (e.g., mean or sum) and partial observability.

---

## 11. Limitations

- **1v1 only**: Team modes (5v5, battle royale) with partial observability are not covered.
- **Static skill within season**: True skill is fixed; real players improve through learning and suffer from fatigue.
- **Single distribution**: Only truncated normal distribution tested; power-law and long-tail distributions are future work.
- **No TrueSkill baseline**: Microsoft's TrueSkill (Herbrich et al., NIPS 2006) is absent due to implementation complexity.
- **Rigid convergence standard**: Triple-threshold AND may not capture per-mechanism trade-offs fairly.

---

## 12. Team & Course Context

- **Course**: ECE3280 — Networks: Technology, Economics and Society
- **Institution**: The Chinese University of Hong Kong, Shenzhen (CUHK-Shenzhen)
- **Textbook**: M. Chiang, *Networked Life: 20 Questions and Answers*, Cambridge University Press, 2012

---

## 13. License

This project is provided for academic and educational purposes. The code and data are shared to support reproducibility of the benchmark results reported in the accompanying course project documentation.
