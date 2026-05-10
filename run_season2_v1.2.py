import pandas as pd
import math
import random
import numpy as np
from scipy.stats import spearmanr, gaussian_kde
import os
from tabulate import tabulate
import matplotlib.pyplot as plt

# ==========================================
# 1. 全局配置与参数
# ==========================================
TOTAL_MATCH_LIMIT = 500000      
SNAPSHOT_INTERVAL = 1000       
PLOT_INTERVAL = 50000          

# 收敛达成标准
TARGET_CORR = 0.90             
TARGET_MSE = 0.10              
TARGET_RANK_MSE = 0.05         

SIGMOID_K = 0.1                
BASE_K_RANDOM = 20             
ALPHA = 0.05                   
MIN_GAIN = 1                   
K_FACTOR = 32                  
ELO_BASE = 400                 
BASE_GAIN = 20                 
BASE_LOSS = 20                 
TENSION = 0.1                  
BIAS_STRENGTH = 500            
TARGET_WIN_RATE = 0.5          
K_COMPENSATION = 0.8           

# --- 活跃度控制参数 ---
HISTORY_WINDOW = 10            
PROB_STEP = 0.1                
MIN_PROB = 0.1                 

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'PingFang SC', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 快速指数表 (Exp Table) - 缩小范围与精度，降低生成耗时
EXP_MIN = -20.0
EXP_MAX = 20.0
EXP_STEPS = 1000  # 精度 0.001
EXP_TABLE = [math.exp(i / EXP_STEPS + EXP_MIN) for i in range(int((EXP_MAX - EXP_MIN) * EXP_STEPS))]

def fast_exp(x):
    """查表代替 math.exp，查不到时退化为原生计算"""
    if x < EXP_MIN or x >= EXP_MAX: 
        return math.exp(x)
    return EXP_TABLE[int((x - EXP_MIN) * EXP_STEPS)]

# 2. 10的幂次表 (Pow10 Table)
POW10_MIN = -10.0
POW10_MAX = 10.0
POW10_STEPS = 1000 # 精度 0.001
POW10_TABLE = [10 ** (i / POW10_STEPS + POW10_MIN) for i in range(int((POW10_MAX - POW10_MIN) * POW10_STEPS))]

def fast_pow10(x):
    """查表代替 10 ** x，查不到时退化为原生计算"""
    if x < POW10_MIN or x >= POW10_MAX: 
        return 10 ** x
    return POW10_TABLE[int((x - POW10_MIN) * POW10_STEPS)]

# 3. 快速对数表 (Log10 Table)
LOG10_MAX = 10000 # 日常场次很难超过1万，缩小查表体积
LOG10_TABLE = [0.0] + [math.log10(max(1, i)) for i in range(1, LOG10_MAX + 1)]

def fast_log10(x):
    """查表代替 math.log10(x)，查不到时退化为原生计算"""
    idx = int(x)
    if idx <= 0: return 0.0
    if idx > LOG10_MAX: return math.log10(x)
    return LOG10_TABLE[idx]

# ==========================================
# 2. 核心数学公式
# ==========================================
def calculate_win_prob_random(skill_a, skill_b):
    return 1 / (1 + fast_exp(-SIGMOID_K * (skill_a - skill_b)))

def calculate_score_change_random(score_winner, score_loser):
    return max(MIN_GAIN, BASE_K_RANDOM + ALPHA * (score_loser - score_winner))

def calculate_expected_score(score_a, score_b):
    return 1 / (1 + fast_pow10((score_b - score_a) / ELO_BASE))

def calculate_dynamic_k(player, is_winner):
    if player['matches_played'] < 5: return K_FACTOR
    wr = player['wins'] / player['matches_played']
    wr_gap = TARGET_WIN_RATE - wr
    factor = 1.0 + max(0, wr_gap * K_COMPENSATION) if is_winner else 1.0 - max(0, wr_gap * K_COMPENSATION)
    return K_FACTOR * max(0.5, factor)

# ==========================================
# 3. 评估模块
# ==========================================
def evaluate_snapshot(users_dict, true_df):
    current_df = pd.DataFrame.from_dict(users_dict, orient='index').reset_index()
    current_df.rename(columns={'index': 'user_id'}, inplace=True)
    merged = pd.merge(true_df[['user_id', 'true_skill']], current_df[['user_id', 'score']], on='user_id')
    
    if merged['score'].nunique() <= 1: return float('nan'), float('nan'), float('nan')
    
    corr, _ = spearmanr(merged['true_skill'], merged['score'])
    
    ts_min, ts_max = merged['true_skill'].min(), merged['true_skill'].max()
    norm_skill = (merged['true_skill'] - ts_min) / (ts_max - ts_min + 1e-9)
    sc_min, sc_max = np.percentile(merged['score'], 1), np.percentile(merged['score'], 99)
    norm_score = np.clip((merged['score'] - sc_min) / (sc_max - sc_min + 1e-9), 0, 1) if sc_max > sc_min else np.zeros_like(merged['score'])
    val_mse = ((norm_skill - norm_score) ** 2).mean()
    
    rank_skill = merged['true_skill'].rank(pct=True)
    rank_score = merged['score'].rank(pct=True)
    rank_mse = ((rank_skill - rank_score) ** 2).mean()
    
    return corr, val_mse, rank_mse

# ==========================================
# 4. 模拟执行引擎
# ==========================================
def run_model(mode_name, true_df):
    print(f"\n>>> 正在运行模型: [{mode_name}]")
    users = true_df.set_index('user_id').to_dict('index')
    user_ids = list(users.keys())
    for uid in user_ids:
        score_val = round(users[uid].get('score', 1000.0))
        users[uid].update({'match_prob': round(users[uid].get('match_prob', 1.0), 2), 'history': [], 'matches_played': 0, 'wins': 0, 'score': score_val})
        if mode_name in ['MMR', 'MMRv2']: 
            users[uid]['mmr'] = round(users[uid].get('mmr', 1000.0))

    total_matches_done = 0
    convergence_match = None
    history_matches = [0]; history_corr = [0.0]; history_val_mse = [1.0]; history_rank_mse = [1.0] 
    plot_snapshots = {}

    def save_snapshot(match_idx):
        scores = []
        win_rates = []
        high_wr_cnt = 0
        low_wr_cnt = 0
        valid_players = 0
        
        for uid in user_ids:
            p = users[uid]
            scores.append(p['score'])
            mp = p['matches_played']
            if mp > 0:
                wr = p['wins'] / mp
                win_rates.append(round(wr, 2))
                if mp >= 10:
                    valid_players += 1
                    if wr > 0.6: high_wr_cnt += 1
                    if wr < 0.4: low_wr_cnt += 1
            else:
                win_rates.append(0.0)
                
        plot_snapshots[match_idx] = {
            'scores': scores,
            'ranks': pd.Series(scores).rank(pct=True).tolist(),
            'win_rates': win_rates,
            'high_wr_pct': round((high_wr_cnt / valid_players) if valid_players > 0 else 0.0, 4),
            'low_wr_pct': round((low_wr_cnt / valid_players) if valid_players > 0 else 0.0, 4)
        }

    def update_player_prob(p):
        if len(p['history']) >= HISTORY_WINDOW:
            recent_wr = sum(p['history'][-HISTORY_WINDOW:]) / HISTORY_WINDOW
            if recent_wr > 0.5:
                p['match_prob'] = min(1.0, round(p['match_prob'] + PROB_STEP, 2))
            elif recent_wr < 0.5:
                p['match_prob'] = max(MIN_PROB, round(p['match_prob'] - PROB_STEP, 2))

    def check_progress():
        nonlocal convergence_match
        if total_matches_done % SNAPSHOT_INTERVAL == 0:
            corr, val_mse, rank_mse = evaluate_snapshot(users, true_df)
            history_matches.append(total_matches_done); history_corr.append(corr); history_val_mse.append(val_mse); history_rank_mse.append(rank_mse)
            print(f"  进度: [{total_matches_done}/{TOTAL_MATCH_LIMIT}] | Spearman: {corr:.6f} | ValMSE: {val_mse:.6f} | RankMSE: {rank_mse:.6f}", end='\r')
            if convergence_match is None and not np.isnan(corr) and corr >= TARGET_CORR and val_mse <= TARGET_MSE and rank_mse <= TARGET_RANK_MSE:
                convergence_match = total_matches_done
                save_snapshot(total_matches_done)
                print(f"\n  ✅ {mode_name} 在第 {total_matches_done} 场达成收敛标准！")

        if total_matches_done % PLOT_INTERVAL == 0:
            save_snapshot(total_matches_done)

    save_snapshot(0)

    while total_matches_done < TOTAL_MATCH_LIMIT:
        active_ids = [uid for uid in user_ids if random.random() <= users[uid]['match_prob']]
        random.shuffle(active_ids)
        
        if mode_name == 'Random':
            for i in range(0, len(active_ids) - 1, 2):
                if total_matches_done >= TOTAL_MATCH_LIMIT: break
                id_a, id_b = active_ids[i], active_ids[i+1]
                p_a, p_b = users[id_a], users[id_b]
                p_a['matches_played'] += 1; p_b['matches_played'] += 1
                total_matches_done += 1 
                
                if random.random() < calculate_win_prob_random(p_a['true_skill'], p_b['true_skill']):
                    gain = calculate_score_change_random(p_a['score'], p_b['score'])
                    p_a['score'] = round(p_a['score'] + gain)
                    p_b['score'] = max(0, round(p_b['score'] - gain))
                    p_a['wins'] += 1; p_a['history'].append(1); p_b['history'].append(0)
                else:
                    gain = calculate_score_change_random(p_b['score'], p_a['score'])
                    p_b['score'] = round(p_b['score'] + gain)
                    p_a['score'] = max(0, round(p_a['score'] - gain))
                    p_b['wins'] += 1; p_a['history'].append(0); p_b['history'].append(1)
                
                update_player_prob(p_a); update_player_prob(p_b)
                check_progress()
        else:
            paired = set()
            for i in range(len(active_ids)):
                id_a = active_ids[i]; 
                if id_a in paired or total_matches_done >= TOTAL_MATCH_LIMIT: continue
                candidates = [uid for uid in active_ids[i+1:] if uid not in paired]
                if not candidates: break
                p_a = users[id_a]; weights = []
                
                if mode_name == 'Elo':
                    for id_b in candidates: weights.append(fast_exp(-(abs(p_a['score'] - users[id_b]['score']) / max(p_a['score'], 1) / 0.05)**2) + 1e-6)
                elif mode_name == 'MMR':
                    for id_b in candidates: weights.append(fast_exp(-(abs(p_a['mmr'] - users[id_b]['mmr']) / max(p_a['mmr'], 1) / 0.05)**2) + 1e-6)
                elif mode_name == 'MMRv2':
                    wr_a = (p_a['wins'] / p_a['matches_played']) if p_a['matches_played'] > 0 else 0.5
                    v_mmr_a = p_a['mmr'] + (wr_a - TARGET_WIN_RATE) * BIAS_STRENGTH
                    for id_b in candidates:
                        wr_b = (users[id_b]['wins'] / users[id_b]['matches_played']) if users[id_b]['matches_played'] > 0 else 0.5
                        v_mmr_b = users[id_b]['mmr'] + (wr_b - TARGET_WIN_RATE) * BIAS_STRENGTH
                        weights.append(fast_exp(-(abs(v_mmr_a - v_mmr_b) / max(v_mmr_a, 1) / 0.05)**2) + 1e-6)
                
                id_b = random.choices(candidates, weights=weights, k=1)[0]
                paired.add(id_a); paired.add(id_b); p_b = users[id_b]
                p_a['matches_played'] += 1; p_b['matches_played'] += 1; total_matches_done += 1
                real_win_prob_a = 1 / (1 + fast_exp(-0.1 * (p_a['true_skill'] - p_b['true_skill'])))
                
                if mode_name == 'Elo':
                    exp_a = calculate_expected_score(p_a['score'], p_b['score'])
                    if random.random() < real_win_prob_a:
                        p_a['score'] = round(p_a['score'] + K_FACTOR * (1 - exp_a))
                        p_b['score'] = max(0, round(p_b['score'] - K_FACTOR * (1 - exp_a)))
                        p_a['wins'] += 1; p_a['history'].append(1); p_b['history'].append(0)
                    else:
                        p_a['score'] = max(0, round(p_a['score'] - K_FACTOR * exp_a))
                        p_b['score'] = round(p_b['score'] + K_FACTOR * exp_a)
                        p_b['wins'] += 1; p_a['history'].append(0); p_b['history'].append(1)
                else:
                    exp_a = calculate_expected_score(p_a['mmr'], p_b['mmr'])
                    k_a = calculate_dynamic_k(p_a, True) if mode_name == 'MMRv2' else K_FACTOR
                    k_b = calculate_dynamic_k(p_b, False) if mode_name == 'MMRv2' else K_FACTOR
                    if random.random() < real_win_prob_a:
                        p_a['mmr'] = round(p_a['mmr'] + k_a * (1 - exp_a))
                        p_b['mmr'] = round(p_b['mmr'] + k_b * (0 - (1-exp_a)))
                        p_a['score'] = round(p_a['score'] + BASE_GAIN + max(0, (p_a['mmr'] - p_a['score']) * TENSION))
                        p_b['score'] = max(0, round(p_b['score'] - (BASE_LOSS + max(0, (p_b['score'] - p_b['mmr']) * TENSION))))
                        p_a['wins'] += 1; p_a['history'].append(1); p_b['history'].append(0)
                        
                        bonus_a = 0
                        if mode_name == 'MMRv2' and len(p_a['history']) >= 3:
                            if all(h == 1 for h in p_a['history'][-3:]):
                                bonus_a = 0.01 * p_a['score']
                    
                        p_a['score'] = round(p_a['score'] + bonus_a)
                    else:
                        p_a['mmr'] = round(p_a['mmr'] + k_a * (0 - exp_a))
                        p_b['mmr'] = round(p_b['mmr'] + k_b * (1 - (1-exp_a)))
                        p_b['score'] = round(p_b['score'] + BASE_GAIN + max(0, (p_b['mmr'] - p_b['score']) * TENSION))
                        p_a['score'] = max(0, round(p_a['score'] - (BASE_LOSS + max(0, (p_a['score'] - p_a['mmr']) * TENSION))))
                        p_b['wins'] += 1; p_a['history'].append(0); p_b['history'].append(1)
                        bonus_b = 0
                        if mode_name == 'MMRv2' and len(p_b['history']) >= 3:
                            if all(h == 1 for h in p_b['history'][-3:]):
                                bonus_b = 0.01 * p_b['score']
                    
                        p_b['score'] = round(p_b['score'] + bonus_b)
                update_player_prob(p_a); update_player_prob(p_b)
                check_progress()

    save_snapshot(TOTAL_MATCH_LIMIT)
    final_corr, final_val_mse, final_rank_mse = evaluate_snapshot(users, true_df)
    
    metrics = {
        "模型名称": mode_name, 
        "收敛场次": convergence_match if convergence_match else "> " + str(TOTAL_MATCH_LIMIT), 
        "Spearman": round(final_corr, 6), 
        "分数MSE": round(final_val_mse, 6), 
        "排名MSE": round(final_rank_mse, 6)
    }
    return metrics, {'matches': history_matches, 'snapshots': plot_snapshots, 'history_corr': history_corr, 'history_val_mse': history_val_mse, 'history_rank_mse': history_rank_mse, 'conv_at': convergence_match}, users

# ==========================================
# 5. 报告与作图 
# ==========================================
def plot_smooth_distribution(ax, data_array, color, label, is_background=False):
    if is_background:
        ax.hist(data_array, bins=40, density=True, alpha=0.25, color='gray', label=label)
    else:
        ax.hist(data_array, bins=40, density=True, histtype='stepfilled', alpha=0.15, color=color)
        try:
            kde = gaussian_kde(data_array, bw_method='scott')
            x_vals = np.linspace(0, 1, 200) 
            ax.plot(x_vals, kde(x_vals), color=color, linewidth=2.5, label=label)
        except np.linalg.LinAlgError:
            pass 
            
if __name__ == "__main__":
    print("🌟 正在读取初始创世数据集，准备开启第二赛季 (Season 2)...")
    
    models = ['Random', 'Elo', 'MMR', 'MMRv2']
    all_res = []; all_plots = {}
    
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    SEASON_DIR = os.path.join(CURRENT_DIR, 'season_2_end')
    SNAPSHOT_DIR = os.path.join(SEASON_DIR, 'snapshots')
    
    for directory in [SEASON_DIR, SNAPSHOT_DIR]:
        if not os.path.exists(directory): 
            os.makedirs(directory)

    for m in models:
        DATA_FILE = os.path.join(CURRENT_DIR, 'season_2_input', f'{m}_dataset.csv')
        if not os.path.exists(DATA_FILE):
            print(f"⚠️ 找不到初始数据文件 {DATA_FILE}，请先运行生成脚本。")
            continue
            
        true_df = pd.read_csv(DATA_FILE)
        res, p_data, final_users = run_model(m, true_df)
        all_res.append(res)
        all_plots[m] = p_data
        
        df_final = pd.DataFrame.from_dict(final_users, orient='index')
        df_final.index.name = 'user_id'
        df_final.to_csv(os.path.join(SEASON_DIR, f'{m}_season_2_end.csv'))
        print(f"  💾 {m} 赛季结算数据已保存至 season_2_end/{m}_season_2_end.csv")

    print("\n正在生成可视化图表与报告...")
    colors = {'Random': '#e74c3c', 'Elo': '#3498db', 'MMR': '#2ecc71', 'MMRv2': '#9b59b6'}
    CONV_PLOT_FILE = os.path.join(SEASON_DIR, 'convergence_plot.png')

    fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 16))
    for m in models:
        ax1.plot(all_plots[m]['matches'][1:], all_plots[m]['history_corr'][1:], label=m, color=colors[m], lw=2)
        ax2.plot(all_plots[m]['matches'][1:], all_plots[m]['history_val_mse'][1:], label=m, color=colors[m], lw=2)
        ax3.plot(all_plots[m]['matches'][1:], all_plots[m]['history_rank_mse'][1:], label=m, color=colors[m], lw=2)
    
    ax1.set_title('排名准确度 (Spearman) 随场次收敛趋势'); ax1.set_ylabel('相关系数'); ax1.axhline(y=TARGET_CORR, color='r', ls='--'); ax1.legend(loc='lower right')
    ax2.set_title('分数形态误差 (分数MSE) 随场次收敛趋势'); ax2.set_ylabel('归一化 MSE'); ax2.axhline(y=TARGET_MSE, color='r', ls='--'); ax2.legend(loc='upper right')
    ax3.set_title('排名位置误差 (排名MSE) 随场次收敛趋势'); ax3.set_xlabel('总对局场次'); ax3.set_ylabel('排名百分位 MSE'); ax3.axhline(y=TARGET_RANK_MSE, color='r', ls='--'); ax3.legend(loc='upper right')
    
    plt.tight_layout(); plt.savefig(CONV_PLOT_FILE, dpi=300); plt.close()

    for m in models:
        current_true_df = pd.read_csv(os.path.join(CURRENT_DIR, 'season_2_input', f'{m}_dataset.csv'))
        true_skills = current_true_df['true_skill'].values
        ts_min, ts_max = true_skills.min(), true_skills.max()
        norm_ts = (true_skills - ts_min) / (ts_max - ts_min + 1e-9)
        true_ranks = pd.Series(true_skills).rank(pct=True).values

        conv_m = all_plots[m]['conv_at']; snap_pts = [conv_m, TOTAL_MATCH_LIMIT] if conv_m else [TOTAL_MATCH_LIMIT]
        fig, axes = plt.subplots(3, len(snap_pts), figsize=(7 * len(snap_pts), 15))
        if len(snap_pts) == 1: axes = axes.reshape(3, 1)
        
        for i, match_num in enumerate(snap_pts):
            data = all_plots[m]['snapshots'][match_num]
            stage_title = f"{'收敛点' if match_num == conv_m else '终点'} (场次:{match_num})"
            
            ax_dist = axes[0, i]
            plot_smooth_distribution(ax_dist, norm_ts, 'gray', '真实实力', is_background=True)
            sc = np.array(data['scores']); sc_min, sc_max = np.percentile(sc, 1), np.percentile(sc, 99)
            n_sc = np.clip((sc - sc_min) / (sc_max - sc_min + 1e-9), 0, 1) if sc_max > sc_min else np.zeros_like(sc)
            plot_smooth_distribution(ax_dist, n_sc, colors[m], f'{m} 分数')
            
            ax_dist.set_title(f"[{m}] {stage_title} - 分数分布")
            ax_dist.set_xlabel('映射刻度 (0.0~1.0)'); ax_dist.set_yticks([])
            ax_dist.set_xticks(np.arange(0.0, 1.1, 0.1)); ax_dist.legend(loc='upper right')
            
            ax_rank = axes[1, i]
            ax_rank.scatter(true_ranks, data['ranks'], alpha=0.5, s=10, color=colors[m])
            ax_rank.plot([0,1],[0,1], 'k--', alpha=0.6)
            
            ax_rank.set_title(f"[{m}] {stage_title} - 排名对齐散点图")
            ax_rank.set_xlabel('真实排名百分位'); ax_rank.set_ylabel('系统分数排名百分位')
            ax_rank.set_xticks(np.arange(0.0, 1.1, 0.1)); ax_rank.set_yticks(np.arange(0.0, 1.1, 0.1))
            
            ax_wr = axes[2, i]
            wrs = np.array(data['win_rates'])
            plot_smooth_distribution(ax_wr, wrs, colors[m], f'{m} 胜率')
            ax_wr.axvline(x=0.4, color='gray', linestyle='--', alpha=0.7)
            ax_wr.axvline(x=0.6, color='gray', linestyle='--', alpha=0.7)
            
            ax_wr.set_title(f"[{m}] {stage_title} - 胜率分布")
            ax_wr.set_xlabel('真实胜率 (0.0~1.0)'); ax_wr.set_yticks([])
            ax_wr.set_xticks(np.arange(0.0, 1.1, 0.1)); ax_wr.legend(loc='upper right')
            
        plt.tight_layout()
        plt.savefig(os.path.join(SNAPSHOT_DIR, f'compare_{m}.png'), dpi=200)
        plt.close()

    # [修改点]：使用 floatfmt 参数控制 tabulate 打印出来的 markdown 表格的浮点数精度
    md_table = tabulate(pd.DataFrame(all_res), headers='keys', tablefmt='pipe', stralign='center', floatfmt=".6f")
    REPORT_FILE = os.path.join(SEASON_DIR, 'S2_benchmark_report.md')
    
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(f"# Season 1 匹配算法综合基准测试报告\n\n## 1. 核心指标统计\n\n{md_table}\n\n## 2. 收敛趋势折线图\n![趋势](./convergence_plot.png)\n\n## 3. 模型关键截面对比与胜率生态\n\n")
        
        for m in models: 
            f.write(f"### ✦ {m} 模型生态报告\n")
            conv_m = all_plots[m]['conv_at']
            snap_pts = [conv_m, TOTAL_MATCH_LIMIT] if conv_m else [TOTAL_MATCH_LIMIT]
            
            f.write("在不同阶段的胜率人群占比（仅统计出场次数 $\ge$ 10 场的活跃玩家）：\n")
            for match_num in snap_pts:
                stage_name = "收敛时刻" if match_num == conv_m else "最终时刻"
                data = all_plots[m]['snapshots'][match_num]
                f.write(f"- **{stage_name} ({match_num}场)**: \n")
                f.write(f"  - 碾压局玩家 (胜率 > 60%): **{data['high_wr_pct']:.2%}**\n")
                f.write(f"  - 坐牢局玩家 (胜率 < 40%): **{data['low_wr_pct']:.2%}**\n")
                
            f.write(f"\n*注：下图自上而下分别为该模型的：【分数平滑分布】、【排名对齐散点】、【胜率平滑分布】。*\n\n")
            f.write(f"![{m}对比](./snapshots/compare_{m}.png)\n\n---\n")
            
    print(f"🎉 赛季 Season 2 运行完毕！所有结果、图表与报告已妥善存放在 {SEASON_DIR} 目录中。")