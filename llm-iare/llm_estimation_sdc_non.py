import os
import pandas as pd
import numpy as np
from typing import Tuple
from scipy.stats import norm
import traceback
import time

# === 概率分布建模 ===
class SDCParams:
    """封装SDC参数的均值和方差"""
    def __init__(self, mean=0, variance=0):
        # 确保方差非负
        self.mean = mean
        self.variance = max(variance, 0.0)

    @property
    def std(self):
        return np.sqrt(self.variance)

    def __add__(self, other):
        """叠加两个分布参数 (假设独立性，方差相加)"""
        if not isinstance(other, SDCParams):
            if isinstance(other, (int, float)):
                return SDCParams(self.mean + other, self.variance)
            raise TypeError("Can only add SDCParams objects or scalars")
        return SDCParams(
            self.mean + other.mean,
            self.variance + other.variance # 方差相加
        )

    def __mul__(self, scalar):
        """缩放分布参数 (均值线性缩放，方差按平方缩放)"""
        if not isinstance(scalar, (int, float)):
            raise TypeError("Can only multiply SDCParams by a scalar")
        return SDCParams(
            self.mean * scalar,
            self.variance * (scalar ** 2) # 方差按平方缩放
        )

    def confidence_interval(self, confidence=0.95):
        """计算置信区间 (假设近似正态分布)"""
        if self.variance <= 1e-12:
            return (self.mean, self.mean)
        try:
            z_score = norm.ppf((1 + confidence) / 2)
            margin = z_score * self.std
            return (self.mean - margin, self.mean + margin)
        except Exception as e:
            print(f"警告: 计算置信区间时出错 - {e}. 返回 NaN 区间.")
            return (np.nan, np.nan)


# === SDC 动态参数配置 (强制使用注意力聚类标签) ===
focused_weight = 1
center_weight = 1
middle_weight = 1
balanced_weight = 1

# === 操作类型系数配置 ===
OP_COEFFICIENTS = {
    "softmax": 5.0,
    "exp": 12.0,
    "rope": 8.0
}

OP_COLUMNS = ["add", "sub", "mul", "div", "exp", "softmax", "rope"]

# === 模块权重配置 ===
residual_weight = 0.72
layernorm_weight_default = 0.59
layernorm_weight_t5 = 0.92

# === 任务/模型特定调整因子 ===
CODEBERT_PRETRAIN_MASKING_RATE = 0.85
CODEBERT_UNMASKED_RATIO = 0.68 * CODEBERT_PRETRAIN_MASKING_RATE

ROBERTA_NUM_CLASSES = 2
ROBERTA_LAST_LAYER_REDUCTION_FACTOR = 1.0 - 1.0 / ROBERTA_NUM_CLASSES


# === 动态加载Attention模式 (强制要求列名一致) ===
def load_layer_rates(file_path):
    """加载 Attention 模式文件，必须包含列：layer, Focused_rate, center_rate, middle_rate, balanced_rate"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"未找到 Attention 模式文件: {file_path}")

    try:
        if file_path.lower().endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
    except Exception as e:
        raise IOError(f"读取 Attention 模式文件 {file_path} 时发生错误: {e}")

    required_columns = ['layer', 'Focused_rate', 'center_rate', 'middle_rate', 'balanced_rate']
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Attention 模式文件 {file_path} 缺失必要列: {missing_cols}")

    layer_rates = {}
    for _, row in df.iterrows():
        try:
            if pd.isna(row['layer']):
                continue
            layer_num = int(row['layer'])
            rates = [
                float(row['Focused_rate']),
                float(row['center_rate']),
                float(row['middle_rate']),
                float(row['balanced_rate'])
            ]
            total = sum(rates)
            if total == 0:
                layer_rates[layer_num] = (0.25, 0.25, 0.25, 0.25)
            else:
                layer_rates[layer_num] = tuple(r / total for r in rates)
        except Exception as e:
            print(f"处理层 {row.get('layer', '未知')} 时出错: {str(e)}")
    return layer_rates


# === 动态参数计算 (返回 SDCParams) ===
def calculate_sdc_base(layer_rates: Tuple[float, float, float, float]):
    """与论文 Eq.(6)-(7) 对齐：返回 SDC_base,l 的均值与方差（SDCParams）"""
    f_rate, c_rate, m_rate, b_rate = layer_rates
    current_total = f_rate + c_rate + m_rate + b_rate
    if not np.isclose(current_total, 1.0) and current_total > 0:
        f_rate /= current_total
        c_rate /= current_total
        m_rate /= current_total
        b_rate /= current_total
    elif current_total == 0:
        f_rate = c_rate = m_rate = b_rate = 0.25

    scaling_factor = 1.0 / 64.0

    weighted_sum = (
        focused_weight * f_rate +
        center_weight * c_rate +
        middle_weight * m_rate +
        balanced_weight * b_rate
    )
    # SDC 均值是绝对值
    mean = scaling_factor * abs(weighted_sum) 

    # SDC 方差计算 (基于注意力聚类比例的多项分布协方差矩阵)
    rates_array = np.array([f_rate, c_rate, m_rate, b_rate])
    # 协方差矩阵 (多项分布)
    cov_matrix = np.diag(rates_array * (1 - rates_array)) - np.outer(rates_array, rates_array)
    weights = np.array([focused_weight, center_weight, middle_weight, balanced_weight]) * scaling_factor
    # 线性组合方差
    variance = weights.T @ cov_matrix @ weights
    variance = max(variance, 0.0)

    return SDCParams(mean, variance)


# === 辅助函数：计算模块的原始贡献 ===
def calculate_component_raw(row, sdc_base: SDCParams):
    """返回 (均值贡献, 方差贡献, N_o) 列表"""
    op_contribs = []
    
    # 模块缩放因子 (如果模块是 FFN)
    module_scale = 1.42 if "FFN" in str(row.get("Component", "")) else 1.0

    for op in OP_COLUMNS:
        N_o = float(row.get(op, 0)) if isinstance(row.get(op, 0), (int, float, np.number)) else 0.0
        if N_o <= 0:
            continue
        
        # SDC 操作系数 (s)
        s = OP_COEFFICIENTS.get(op, 1.0) * module_scale
        
        # 均值贡献: mu_o = sdc_base.mean * s
        mean_contrib = sdc_base.mean * s
        
        # 方差贡献: sigma_o^2 = sdc_base.variance * s^2
        variance_contrib = sdc_base.variance * (s ** 2)
        
        op_contribs.append((mean_contrib, variance_contrib, N_o))
        
    return op_contribs

# === 替换 calculate_layer_sdc (修复方差计算) ===
def calculate_layer_sdc(layer_df, layer_num, model_type, layer_rates):
    try:
        sdc_base = calculate_sdc_base(layer_rates) # 包含非零方差
        
        depth_weight = 1 + 0.027 * layer_num
        ln_weight = layernorm_weight_t5 if model_type == "T5" else layernorm_weight_default
        
        # 计算总操作数用于加权 (Normalization factor)
        total_ops = sum(layer_df[op].sum() for op in OP_COLUMNS)
        if total_ops == 0:
            return SDCParams(0.0, 0.0)

        # 累积层的总 SDC 参数
        total_layer_sdc_mean = 0.0
        total_layer_sdc_variance = 0.0 # 用于方差的单独累积

        for _, row in layer_df.iterrows():
            # 获取模块中每个操作的 (均值贡献, 方差贡献, 操作次数)
            op_params = calculate_component_raw(row, sdc_base)
            
            if not op_params:
                continue
            
            # --- 模块 SDC 的计算 ---
            
            # 1. 模块 SDC 均值 (mu_m): 
            # 模块均值是所有操作均值贡献的加权和 (N_o / total_ops)
            mu_m = sum(mean_c * (N_o / total_ops) for mean_c, _, N_o in op_params)
            
            # 2. 模块 SDC 方差 (sigma_m^2):
            # 假设操作 SDC 彼此独立，模块方差是所有操作方差贡献的加权和
            # SDC 的期望值是 $\sum N_o \cdot \mu_o$
            # SDC 的方差是 $\sum N_o^2 \cdot \sigma_o^2$ (如果 $N_o$ 是常数)
            # 由于这里 $\mu_m$ 和 $\sigma_m^2$ 是被除以 $total\_ops$ 进行归一化的，
            # 并且假设每个 op 发生的概率与 $N_o/total\_ops$ 相关，
            # 模块总方差可以简化为单个操作方差的加权平均
            
            # 模块方差累积： 
            # 累积所有操作的方差贡献，然后归一化
            # $Var(M) = \sum_{o} \left( \frac{N_o}{N_{total}} \right)^2 Var(O_o)$ 
            # 这里简化为： $Var(M) \approx \frac{1}{N_{total}^2} \sum_{o} N_o^2 \cdot Var(O_o)$
            # 另一个简化方式（直接使用方差率）：
            
            # 模块方差 (修正：按操作数加权，并归一化)
            sigma_m_sq = sum(variance_c * (N_o / total_ops) for _, variance_c, N_o in op_params)
            
            # --- 累加到 Layer SDC ---
            
            # 深度/Layernorm/Residual 权重 (Alpha)
            name = str(row.get("Component", ""))
            alpha = depth_weight
            if "Attention" in name or "FFN" in name:
                alpha = ln_weight * residual_weight * depth_weight
            
            # 累加均值 (线性叠加)
            total_layer_sdc_mean += mu_m * alpha
            
            # 累加方差 (方差按平方缩放后相加，因为 $Var(\alpha X) = \alpha^2 Var(X)$)
            total_layer_sdc_variance += sigma_m_sq * (alpha ** 2)

        return SDCParams(total_layer_sdc_mean, total_layer_sdc_variance)
    
    except Exception as e:
        print(f"层 {layer_num} 错误: {e}")
        traceback.print_exc()
        return SDCParams(0.0, 0.0)


# === 任务标量 τ_task ===
def compute_tau_task(model_type, max_layer_num=None):
    if model_type == "CodeBert":
        return CODEBERT_UNMASKED_RATIO
    if model_type == "Roberta":
        return ROBERTA_LAST_LAYER_REDUCTION_FACTOR
    return 1.0


# === 主预测函数 ===
def predict_model_sdc_with_variance(file_path, layer_rates_dict, confidence_level):
    try:
        df = pd.read_excel(file_path)
        essential_cols = ["ModelType", "LayerNum", "Component", "hidden_size", "token", "batch_size"] + OP_COLUMNS
        missing_cols = [col for col in essential_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"操作统计文件 {file_path} 缺失必要列: {missing_cols}")

        model_type = df["ModelType"].iloc[0]
        if pd.isna(model_type):
            raise ValueError("ModelType 列为空")

        df['LayerNum'] = df['LayerNum'].fillna(-1).astype(int)
        for col in OP_COLUMNS + ["hidden_size", "token", "batch_size"]:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df["total_ops"] = df[OP_COLUMNS].sum(axis=1)
        df["input_size"] = df["batch_size"] * df["token"] * df["hidden_size"]
        total_input_size = df["input_size"].sum()
        max_layer_num = df['LayerNum'].max()

        total_model_sdc = SDCParams(0.0, 0.0)

        for layer_num in sorted(df['LayerNum'].unique()):
            if layer_num == -1:
                continue

            layer_df = df[df['LayerNum'] == layer_num].copy()
            layer_ops = layer_df["total_ops"].sum()
            layer_input = layer_df["input_size"].sum()

            if layer_ops == 0:
                continue

            layer_rates = layer_rates_dict.get(layer_num, (0.25, 0.25, 0.25, 0.25))
            
            # 调用修复后的函数，返回的 SDCParams 包含非零方差
            layer_sdc_params = calculate_layer_sdc(layer_df, layer_num, model_type, layer_rates) 
            
            # 模型的加权
            input_ratio = layer_input / total_input_size if total_input_size > 0 else 0.0
            
            # 根据 input_ratio 进行缩放和累加
            weighted_layer_params = layer_sdc_params * input_ratio
            total_model_sdc += weighted_layer_params

        # 任务标量缩放
        tau_task = compute_tau_task(model_type, max_layer_num)
        total_model_sdc = total_model_sdc * tau_task

        return total_model_sdc

    except Exception as e:
        print(f"预测失败 ({file_path}): {str(e)}")
        traceback.print_exc()
        return None


# === 主程序 ===
if __name__ == "__main__":
    start_time = time.time()
    SUPPORTED_MODELS = ["PubMedBert", "CodeBert", "Roberta", "T5encoder", "T5decoder", "GPT2", "Bert-Small", "Bert-Medium", "Bert-Base"]
    CONFIDENCE_LEVEL = 0.95

    # 假设这些目录已存在，如果不存在需要手动创建或更改路径
    INPUT_ATTENTION_BASE_DIR = "./model_attention4/"
    INPUT_OPS_BASE_DIR = "./model_processing/"
    OUTPUT_ESTIMATION_DIR = "./model_estimation_non/"

    print("可用模型分析工具:")
    for i, model in enumerate(SUPPORTED_MODELS, 1):
        print(f"{i}. {model}")

    try:
        choice_input = input(f"\n请选择模型编号 (1-{len(SUPPORTED_MODELS)}) 或名称: ").strip()
        if choice_input.isdigit():
            choice_index = int(choice_input) - 1
            if not (0 <= choice_index < len(SUPPORTED_MODELS)):
                raise ValueError("模型编号超出范围")
            model_name = SUPPORTED_MODELS[choice_index]
        elif choice_input in SUPPORTED_MODELS:
            model_name = choice_input
        else:
            raise ValueError("无效选择")

        model_attention_dir = os.path.join(INPUT_ATTENTION_BASE_DIR, f"{model_name}_attention_analysis_results/")
        model_ops_dir = os.path.join(INPUT_OPS_BASE_DIR, f"{model_name}_detailed_ops/")
        output_estimation_path = os.path.join(OUTPUT_ESTIMATION_DIR, f"{model_name}_estimation_sdc.xlsx")

        os.makedirs(OUTPUT_ESTIMATION_DIR, exist_ok=True)

        all_results = []
        print(f"\n--- 开始处理 {model_name} 模型的10个输入文件 ---")

        for i in range(1, 11):
            attention_file = f"{model_name}_input_{i}_attention_kmeans_per_layer.xlsx"
            ops_file = f"{model_name}_input_{i}_detailed_ops.xlsx"

            attention_path = os.path.join(model_attention_dir, attention_file)
            ops_path = os.path.join(model_ops_dir, ops_file)

            print(f"\n处理输入 {i}...")
            try:
                print(f"  加载 Attention 模式: {attention_path}")
                # 步骤 1: 加载 Attention 模式
                layer_rates = load_layer_rates(attention_path)

                if not os.path.exists(ops_path):
                    raise FileNotFoundError(f"操作统计文件不存在: {ops_path}")

                print(f"  分析操作统计: {ops_path}")
                # 步骤 2: 预测 SDC (现在会计算方差)
                result = predict_model_sdc_with_variance(ops_path, layer_rates, CONFIDENCE_LEVEL)

                if result:
                    ci_l, ci_u = result.confidence_interval(CONFIDENCE_LEVEL)
                    all_results.append({
                        'Input_Number': i,
                        'Predicted_SDC_Mean': result.mean,
                        'Predicted_SDC_Variance': result.variance,
                        'Predicted_SDC_Std': result.std,
                        f'SDC_{int(CONFIDENCE_LEVEL*100)}%_CI_Lower': ci_l,
                        f'SDC_{int(CONFIDENCE_LEVEL*100)}%_CI_Upper': ci_u
                    })
                    print(f"  输入 {i} 完成. SDC Mean: {result.mean:.6f}, Variance: {result.variance:.12f}")
                else:
                    print(f"  输入 {i} 失败。")

            except Exception as e:
                print(f"  输入 {i} 处理失败: {str(e)}")
                # traceback.print_exc() # 保持原代码中的打印，以便调试

        if all_results:
            pd.DataFrame(all_results).to_excel(output_estimation_path, index=False)
            print(f"\n--- 所有输入处理完毕 ---")
            print(f"结果保存: {output_estimation_path}")
        else:
            print("\n--- 无有效结果 ---")

    except Exception as e:
        print(f"程序错误: {str(e)}")
        traceback.print_exc()

    print(f"总耗时: {time.time() - start_time:.2f} 秒")