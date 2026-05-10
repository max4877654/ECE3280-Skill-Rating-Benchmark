import pandas as pd
import numpy as np
import os
from scipy.stats import truncnorm

# ==========================================
# 1. 全局配置
# ==========================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 目录配置 (读取S1的输出，生成S2的输入)
PREV_SEASON_DIR = os.path.join(CURRENT_DIR, 'season_1_end')
NEXT_SEASON_INPUT_DIR = os.path.join(CURRENT_DIR, 'season_2_input')
MODELS = ['Random', 'Elo', 'MMR', 'MMRv2']

if not os.path.exists(NEXT_SEASON_INPUT_DIR):
    os.makedirs(NEXT_SEASON_INPUT_DIR)

# 实力增长系数 (控制基础涨幅的力度)
SKILL_GROWTH_FACTOR = 3.0  

# ==========================================
# 2. 核心处理函数
# ==========================================
def calculate_raw_new_skill(row):
    """计算不受限的理论实力增长值"""
    matches = row.get('matches_played', 0)
    wins = row.get('wins', 0)
    current_skill = row['true_skill']
    
    if matches == 0:
        return current_skill
        
    win_rate = wins / matches
    
    if win_rate < 0.45:
        growth = 0.0
    else:
        # 基础理论增长值：场次的对数收益 * 胜率权重 * 成长系数
        growth = np.log10(matches + 1) * win_rate * SKILL_GROWTH_FACTOR
    
    return current_skill + growth

def process_veterans(df):
    """处理老玩家：计算增长 -> 全局归一化 -> 分数软重置 -> 清空记录"""
    
    # 1. 计算所有玩家新赛季的“理论裸分 (raw_skill)”
    df['raw_skill'] = df.apply(calculate_raw_new_skill, axis=1)
    
    # 2. 全局归一化到 [30, 100] 区间
    min_skill = df['raw_skill'].min()
    max_skill = df['raw_skill'].max()
    
    if max_skill > min_skill:
        # Min-Max Scaling 公式
        df['true_skill'] = 30.0 + ((df['raw_skill'] - min_skill) / (max_skill - min_skill)) * (100.0 - 30.0)
    else:
        df['true_skill'] = 65.0 
        
    # 实力保留两位小数，并删去中间变量
    df['true_skill'] = df['true_skill'].round(2)
    df = df.drop(columns=['raw_skill'])
    
    # 3. 分数软重置
    df['score'] = (1000.0 + 0.1 * df['score']).round()
    if 'mmr' in df.columns:
        df['mmr'] = (1000.0 + 0.1 * df['mmr']).round()
        
    # 4. 清理上赛季的对局与活跃度状态
    df['matches_played'] = 0
    df['wins'] = 0
    df['history'] = '[]'
    df['match_prob'] = 1.0 
    
    return df

def generate_new_players(batch_prefix, count, mu=50.0, sigma=15.0):
    """
    高度定制化的玩家生成器 (截断正态分布)
    - mu: 均值 (想造菜鸟就设低，想造高手就设高)
    - sigma: 标准差 (越小，人群越密集)
    """
    user_ids = [f"{batch_prefix}_{i:04d}" for i in range(count)]
    
    lower, upper = 30.0, 100.0
    a, b = (lower - mu) / sigma, (upper - mu) / sigma
    
    raw_skills = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=count)
    true_skills = np.round(raw_skills, 2)
        
    df = pd.DataFrame({
        'user_id': user_ids,
        'true_skill': true_skills,
        'score': 1000.0,         # 所有人无论强弱，进场统统 1000 分
        'mmr': 1000.0,           
        'match_prob': 1.0,       
        'matches_played': 0,
        'wins': 0,
        'history': '[]'
    })
    return df.set_index('user_id')

# ==========================================
# 3. 赛季重启主流程
# ==========================================
if __name__ == "__main__":
    print("🌟 开始进行赛季重置 (老玩家归一化 + 注入各阶层新玩家)...")
    
    # ----------------------------------------------------
    # [模块 A]：手动注入绝对单体特殊玩家
    # ----------------------------------------------------
    manual_players = [
    ]
    df_manual = pd.DataFrame(manual_players).set_index('user_id')
    
    # ----------------------------------------------------
    # [模块 B]：程序化批量生成各种生态阶层的新玩家
    # ----------------------------------------------------
    print(">>> 正在生成新赛季的各阶层群体...")
    
    # 1. 正常大盘萌新 (生成 500 人，均值 50，分布较散)
    df_normal = generate_new_players(batch_prefix="S2_Norm", count=500, mu=50.0, sigma=15.0)
    
    # 2. 大量极端菜鸟 (生成 300 人，均值 35，标准差 5 -> 紧紧贴在 30 分底线附近的大批人群)
    df_noobs = generate_new_players(batch_prefix="S2_Noob", count=300, mu=35.0, sigma=5.0)
    
    # 3. 大量极端高手 (生成 200 人，均值 95，标准差 5 -> 紧紧贴在 100 分天花板附近的大批代练/高玩)
    df_pros = generate_new_players(batch_prefix="S2_Pro", count=200, mu=95.0, sigma=5.0)
    
    # 将手动玩家和三批不同生态的群体合并
    df_all_new = pd.concat([df_normal, df_noobs, df_pros, df_manual])
    
    # ----------------------------------------------------
    # [模块 C]：读取结算数据 -> 处理老玩家 -> 追加新玩家
    # ----------------------------------------------------
    for m in MODELS:
        old_file = os.path.join(PREV_SEASON_DIR, f'{m}_season_1_end.csv')
        if not os.path.exists(old_file):
            print(f"⚠️ 找不到 {m} 的上赛季数据: {old_file}，跳过此模型。")
            continue
            
        print(f"🔄 正在处理模型数据: [{m}] ...")
        
        # 1. 读取上赛季结算数据
        df_old = pd.read_csv(old_file, index_col='user_id')
        
        # 2. 处理老玩家
        df_veterans = process_veterans(df_old)
        
        # 3. 追加所有新群体
        df_season_2 = pd.concat([df_veterans, df_all_new])
        
        # 4. 清理冗余属性
        if m not in ['MMR', 'MMRv2'] and 'mmr' in df_season_2.columns:
            df_season_2 = df_season_2.drop(columns=['mmr'])
            
        # 5. 落盘
        out_path = os.path.join(NEXT_SEASON_INPUT_DIR, f'{m}_dataset.csv')
        df_season_2.to_csv(out_path, encoding='utf-8')
        
        print(f"   ✅ [{m}] 准备完毕！老玩家: {len(df_veterans)}人, 新增生态: {len(df_all_new)}人 -> 总人口: {len(df_season_2)}人。")

    print(f"\n 赛季重置完成！所有新生态数据已保存在 {NEXT_SEASON_INPUT_DIR} 中。")