import os
import pandas as pd
import numpy as np
from typing import Tuple
from scipy.stats import norm
import traceback
import time
import argparse

# === 概率分布建模 (SDCParams 类保持不变) ===
class SDCParams:
    """封装SDC参数的均值和方差"""
    def __init__(self, mean=0, variance=0):
        self.mean = mean
        self.variance = max(variance, 0.0)

    @property
    def std(self):
        return np.sqrt(self.variance)

    def __add__(self, other):
        if not isinstance(other, SDCParams):
            if isinstance(other, (int, float)):
                return SDCParams(self.mean + other, self.variance)
            raise TypeError("Can only add SDCParams objects or scalars")
        return SDCParams(self.mean + other.mean, self.variance + other.variance)

    def __mul__(self, scalar):
        if not isinstance(scalar, (int, float)):
            raise TypeError("Can only multiply SDCParams by a scalar")
        return SDCParams(self.mean * scalar, self.variance * (scalar ** 2))

    def confidence_interval(self, confidence=0.95):
        if self.variance <= 1e-12:
            return (self.mean, self.mean)
        try:
            z_score = norm.ppf((1 + confidence) / 2)
            margin = z_score * self.std
            return (self.mean - margin, self.mean + margin)
        except:
            return (np.nan, np.nan)


# === SDC 动态参数配置 (注意力权重保持硬编码) ===
# 这四个值不参与优化，直接硬编码为初始值
FOCUSED_WEIGHT = 2.0
CENTER_WEIGHT = 0.0
MIDDLE_WEIGHT = -0.5
BALANCED_WEIGHT = -2.0

# === 操作类型系数配置 (保持不变) ===
OP_COEFFICIENTS = {
    "softmax": 5.0,
    "exp": 12.0,
    "rope": 8.0
}
OP_COLUMNS = ["add", "sub", "mul", "div", "exp", "softmax", "rope"]

# === 任务特定调整因子 (CODEBERT_UNMASKED_RATIO 定义修改为依赖参数) ===
CODEBERT_PRETRAIN_MASKING_RATE = 0.85
# CODEBERT_UNMASKED_RATIO = 0.8 * CODEBERT_PRETRAIN_MASKING_RATE # 原始行
# 🌟 CODEBERT_UNMASKED_RATIO 现在在运行时计算
ROBERTA_NUM_CLASSES = 2
ROBERTA_LAST_LAYER_REDUCTION_FACTOR = 1.0 - 1.0 / ROBERTA_NUM_CLASSES


# === 动态加载Attention模式 (保持不变) ===
def load_layer_rates(file_path):
    """加载 Attention 模式文件"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"未找到 Attention 模式文件: {file_path}")
    try:
        df = pd.read_csv(file_path) if file_path.lower().endswith(".csv") else pd.read_excel(file_path)
    except Exception as e:
        raise IOError(f"读取 Attention 模式文件 {file_path} 时发生错误: {e}")
    
    required_columns = ['layer', 'Focused_rate', 'center_rate', 'middle_rate', 'balanced_rate']
    if any(col not in df.columns for col in required_columns):
        raise ValueError(f"Attention 模式文件 {file_path} 缺失必要列")
    
    layer_rates = {}
    for _, row in df.iterrows():
        try:
            if pd.isna(row['layer']): continue
            layer_num = int(row['layer'])
            rates = [float(row[col]) for col in required_columns[1:]]
            total = sum(rates)
            layer_rates[layer_num] = tuple(r / total for r in rates) if total > 0 else (0.25, 0.25, 0.25, 0.25)
        except:
            continue
    return layer_rates


# === 动态参数计算 (使用硬编码的注意力权重，保持不变) ===
def calculate_sdc_base(layer_rates: Tuple[float, float, float, float]):
    """计算 SDC_base,l 的均值与方差（SDCParams）"""
    f_rate, c_rate, m_rate, b_rate = layer_rates
    # 归一化 (如果需要)
    current_total = f_rate + c_rate + m_rate + b_rate
    if not np.isclose(current_total, 1.0) and current_total > 0:
        f_rate /= current_total
        c_rate /= current_total
        m_rate /= current_total
        b_rate /= current_total
    
    scaling_factor = 1.0 / 64.0

    weighted_sum = (
        FOCUSED_WEIGHT * f_rate +
        CENTER_WEIGHT * c_rate +
        MIDDLE_WEIGHT * m_rate +
        BALANCED_WEIGHT * b_rate
    )
    mean = scaling_factor * abs(weighted_sum)  

    rates_array = np.array([f_rate, c_rate, m_rate, b_rate])
    cov_matrix = np.diag(rates_array * (1 - rates_array)) - np.outer(rates_array, rates_array)
    weights = np.array([FOCUSED_WEIGHT, CENTER_WEIGHT, MIDDLE_WEIGHT, BALANCED_WEIGHT]) * scaling_factor
    variance = weights.T @ cov_matrix @ weights
    variance = max(variance, 0.0)

    return SDCParams(mean, variance)


# === 辅助函数：计算模块的原始贡献 (传入 FFN 权重，保持不变) ===
def calculate_component_raw(row, sdc_base: SDCParams, ffn_scale: float):
    """返回 (均值贡献, 方差贡献, N_o) 列表"""
    op_contribs = []
    
    # 模块缩放因子 (使用传入的 ffn_scale)
    module_scale = ffn_scale if "FFN" in str(row.get("Component", "")) else 1.0

    for op in OP_COLUMNS:
        N_o = float(row.get(op, 0)) if isinstance(row.get(op, 0), (int, float, np.number)) else 0.0
        if N_o <= 0: continue
        
        s = OP_COEFFICIENTS.get(op, 1.0) * module_scale
        mean_contrib = sdc_base.mean * s
        variance_contrib = sdc_base.variance * (s ** 2)
        op_contribs.append((mean_contrib, variance_contrib, N_o))
        
    return op_contribs

# === 计算层 SDC (传入所有模块权重，保持不变) ===
def calculate_layer_sdc(layer_df, layer_num, model_type, layer_rates, 
                        residual_weight: float, layernorm_weight_default: float, 
                        layernorm_weight_t5: float, ffn_scale: float,
                        depth_factor: float):
    
    try:
        sdc_base = calculate_sdc_base(layer_rates) # 不需传入注意力权重，因为已硬编码
        
        # 🌟 深度权重使用传入的 depth_factor
        depth_weight = 1 + depth_factor * layer_num 
        
        ln_weight = layernorm_weight_t5 if model_type == "T5" else layernorm_weight_default
        
        total_ops = sum(layer_df[op].sum() for op in OP_COLUMNS)
        if total_ops == 0: return SDCParams(0.0, 0.0)

        total_layer_sdc_mean = 0.0
        total_layer_sdc_variance = 0.0  

        for _, row in layer_df.iterrows():
            op_params = calculate_component_raw(row, sdc_base, ffn_scale)
            
            mu_m = sum(mean_c * (N_o / total_ops) for mean_c, _, N_o in op_params)
            sigma_m_sq = sum(variance_c * (N_o / total_ops) for _, variance_c, N_o in op_params)
            
            name = str(row.get("Component", ""))
            alpha = depth_weight
            if "Attention" in name or "FFN" in name or model_type == "Qwen":
                # 🌟 使用传入的 residual_weight
                alpha = ln_weight * residual_weight * depth_weight 
            
            total_layer_sdc_mean += mu_m * alpha
            total_layer_sdc_variance += sigma_m_sq * (alpha ** 2)

        return SDCParams(total_layer_sdc_mean, total_layer_sdc_variance)
        
    except Exception as e:
        return SDCParams(0.0, 0.0)


# === 任务标量 τ_task (修改为接受 rtd_effect 参数) ===
def compute_tau_task(model_type, rtd_effect_factor: float, max_layer_num=None):
    if model_type == "CodeBert":
        # 🌟 使用 rtd_effect_factor 替代硬编码的 0.8
        CODEBERT_UNMASKED_RATIO = rtd_effect_factor * CODEBERT_PRETRAIN_MASKING_RATE 
        return CODEBERT_UNMASKED_RATIO
    if model_type == "Roberta":
        return ROBERTA_LAST_LAYER_REDUCTION_FACTOR
    if model_type == "Qwen":
        return 1.0
    return 1.0


# === 主预测函数 (增加 rtd_effect_factor 参数) ===
def predict_model_sdc_with_variance(file_path, layer_rates_dict, confidence_level, 
                                    current_model_name, params_dict):
    try:
        # 解包参数
        residual_weight = params_dict['residual_weight']
        layernorm_weight_default = params_dict['layernorm_weight_default']
        layernorm_weight_t5 = params_dict['layernorm_weight_t5']
        ffn_scale = params_dict['ffn_scale']
        depth_factor = params_dict['depth_factor']
        # 🌟 新增 RTD 效应参数
        rtd_effect_factor = params_dict['rtd_effect_factor']
        
        df = pd.read_excel(file_path)
        
        # ... (模型类型推断和数据预处理，与原代码相同)
        if "Qwen2.5" in current_model_name:
            model_type = "Qwen"
        elif "T5" in current_model_name:
            model_type = "T5"
        elif df["ModelType"].iloc[0].startswith("Bert"):
            model_type = "Bert"
        else:
            model_type = df["ModelType"].iloc[0]

        df['LayerNum'] = df['LayerNum'].fillna(-1).astype(int)
        for col in OP_COLUMNS + ["hidden_size", "token", "batch_size"]:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df["total_ops"] = df[OP_COLUMNS].sum(axis=1)
        df["input_size"] = df["batch_size"] * df["token"] * df["hidden_size"]
        total_input_size = df["input_size"].sum()
        max_layer_num = df['LayerNum'].max()
        # ... (省略数据加载和预处理部分)

        total_model_sdc = SDCParams(0.0, 0.0)

        for layer_num in sorted(df['LayerNum'].unique()):
            if layer_num == -1: continue

            layer_df = df[df['LayerNum'] == layer_num].copy()
            layer_input = layer_df["input_size"].sum()

            if layer_df["total_ops"].sum() == 0: continue

            layer_rates = layer_rates_dict.get(layer_num, (0.25, 0.25, 0.25, 0.25))
            
            # 传入所有架构权重参数
            layer_sdc_params = calculate_layer_sdc(
                layer_df, layer_num, model_type, layer_rates, 
                residual_weight, layernorm_weight_default, 
                layernorm_weight_t5, ffn_scale, depth_factor
            )
            
            input_ratio = layer_input / total_input_size if total_input_size > 0 else 0.0
            
            weighted_layer_params = layer_sdc_params * input_ratio
            total_model_sdc += weighted_layer_params

        # 🌟 调用 compute_tau_task 时传入 rtd_effect_factor
        tau_task = compute_tau_task(model_type, rtd_effect_factor, max_layer_num)
        total_model_sdc = total_model_sdc * tau_task

        return total_model_sdc

    except Exception as e:
        # print(f"预测失败 ({file_path}): {str(e)}")
        # traceback.print_exc()
        return None


# === 主程序：命令行参数解析和文件命名修改 (增加 --rtd_effect) ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于注意力模式的 SDC 预测工具，优化架构调整因子和任务相关因子。")
    # 🌟 架构权重参数 (对应您指定的五个)
    parser.add_argument("--residual", type=float, default=0.6, help="Residual connection 权重 (默认: 0.6)")
    parser.add_argument("--layernorm_default", type=float, default=0.7, help="标准 LayerNorm 权重 (默认: 0.7)")
    parser.add_argument("--layernorm_t5", type=float, default=0.8, help="T5 LayerNorm 权重 (默认: 0.8)")
    parser.add_argument("--ffn_scale", type=float, default=1.3, help="FFN 模块 SDC 缩放因子 (默认: 1.3)")
    parser.add_argument("--depth_factor", type=float, default=0.02, help="层深度因子 (默认: 0.02)")
    
    # 🌟 新增 RTD 效应参数
    parser.add_argument("--rtd_effect", type=float, default=0.8, 
                        help="RTD 效应因子 (用于 CodeBert 任务标量计算，默认: 0.8)")
    
    # 🌟 增加模型名称参数，实现非交互式运行
    parser.add_argument("--model_name", required=True, help="要处理的模型名称 (如: OPT-350M)")

    args = parser.parse_args()

    # 将参数打包成字典，方便传入函数
    optimization_params = {
        'residual_weight': args.residual,
        'layernorm_weight_default': args.layernorm_default,
        'layernorm_weight_t5': args.layernorm_t5,
        'ffn_scale': args.ffn_scale,
        'depth_factor': args.depth_factor,
        # 🌟 添加 RTD 效应参数
        'rtd_effect_factor': args.rtd_effect,
    }

    # 创建一个短字符串用于文件名，包含关键参数
    param_tag = (
        f"r{args.residual:.2f}_ld{args.layernorm_default:.2f}_lt{args.layernorm_t5:.2f}_ffn{args.ffn_scale:.2f}_df{args.depth_factor:.3f}_rtd{args.rtd_effect:.2f}"
    ).replace('.', 'p').replace('-', 'n') 

    start_time = time.time()
    
    # 检查模型名称是否在支持列表中（可选，但推荐保留）
    SUPPORTED_MODELS = ["PubMedBert", "CodeBert", "Roberta", "T5encoder", "T5decoder", "GPT2"]
    current_model_name = args.model_name
    if current_model_name not in SUPPORTED_MODELS:
        print(f"警告: 模型名称 {current_model_name} 不在支持列表中，但将尝试运行。")

    CONFIDENCE_LEVEL = 0.95

    INPUT_ATTENTION_BASE_DIR = "./model_attention4/"
    INPUT_OPS_BASE_DIR = "./model_processing/"
    OUTPUT_ESTIMATION_DIR = "./model_estimation4test/"
    
    model_attention_dir = os.path.join(INPUT_ATTENTION_BASE_DIR, f"{current_model_name}_attention_analysis_results/")
    model_ops_dir = os.path.join(INPUT_OPS_BASE_DIR, f"{current_model_name}_detailed_ops/")
    
    # 🌟 修改输出文件名：包含参数标签
    output_estimation_filename = f"{current_model_name}_estimation_sdc_{param_tag}.xlsx"
    output_estimation_path = os.path.join(OUTPUT_ESTIMATION_DIR, output_estimation_filename)
    
    os.makedirs(OUTPUT_ESTIMATION_DIR, exist_ok=True)

    all_results = []
    
    # ... (省略打印信息，保持脚本简洁)

    for i in range(1, 11):
        attention_file = f"{current_model_name}_input_{i}_attention_kmeans_per_layer.xlsx"
        ops_file = f"{current_model_name}_input_{i}_detailed_ops.xlsx"

        attention_path = os.path.join(model_attention_dir, attention_file)
        ops_path = os.path.join(model_ops_dir, ops_file)

        try:
            layer_rates = load_layer_rates(attention_path)
            if not os.path.exists(ops_path): raise FileNotFoundError(f"操作统计文件不存在: {ops_path}")

            result = predict_model_sdc_with_variance(ops_path, layer_rates, CONFIDENCE_LEVEL, current_model_name, optimization_params)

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
        except Exception as e:
            continue

    if all_results:
        pd.DataFrame(all_results).to_excel(output_estimation_path, index=False)
        # print(f"结果保存: {output_estimation_path}")
    
    # 返回文件名，供对比脚本使用 (可选，对比脚本可以通过参数标签推断)
    print(f"COMPLETED_TAG:{param_tag}")