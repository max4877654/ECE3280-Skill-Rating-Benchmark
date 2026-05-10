import pandas as pd
import numpy as np
import os
from scipy.stats import truncnorm  # 【新增】：导入截断正态分布

# ==========================================
# 1. 全局配置 
# ==========================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, 'result')           
MODELS = ['Random', 'Elo', 'MMR', 'MMRv2']

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ==========================================
# 2. 玩家生成核心函数
# ==========================================
def generate_users(batch_prefix='S1_main', num_users=10000, seed=42):
    """
    生成测试集用户：
    - 采用截断正态分布 (Truncated Normal Distribution)
    - 完美限制在 30-100 之间，且彻底消除最低分/最高分的数值堆积突刺
    """
    np.random.seed(seed)
    
    # 定义分布参数
    mu, sigma = 50.0, 15.0
    lower, upper = 30.0, 100.0
    
    # 计算标准正态分布的边界 z-score
    a, b = (lower - mu) / sigma, (upper - mu) / sigma
    
    # 使用 truncnorm 生成绝对平滑、无突刺的截断数据
    raw_skills = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=num_users)
    
    user_ids = [f"{batch_prefix}_{i:04d}" for i in range(1, num_users + 1)]
    
    users_df = pd.DataFrame({
        'user_id': user_ids,
        'true_skill': np.round(raw_skills, 2),
        'score': 1000.0,         
        'mmr': 1000.0,           
        'match_prob': 1.0,       
        'matches_played': 0,
        'wins': 0,
        'history': '[]'
    })
    
    return users_df

# ==========================================
# 3. 分发与追加逻辑
# ==========================================
def export_to_models(df):
    for m in MODELS:
        file_path = os.path.join(OUTPUT_DIR, f'{m}_dataset.csv')
        file_exists = os.path.exists(file_path)
        
        df_model = df.copy()
        
        if m not in ['MMR', 'MMRv2']:
            df_model = df_model.drop(columns=['mmr'])
            
        df_model.to_csv(
            file_path, 
            mode='a' if file_exists else 'w', 
            index=False, 
            header=not file_exists,
            encoding='utf-8'
        )
        
        action = "追加到" if file_exists else "创建了"
        print(f"[{m}] 成功{action} {file_path}，写入 {len(df_model)} 名用户。")

# ==========================================
# 4. 执行入口
# ==========================================
if __name__ == "__main__":
    print(">>> 正在生成无突刺边缘的平滑基础玩家数据...")
    df_main = generate_users(batch_prefix="S1_main", num_users=10000, seed=42)
    export_to_models(df_main)