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
        self.mean = mean
        self.variance = max(variance, 0.0)

    @property
    def std(self):
        return np.sqrt(max(self.variance, 0.0))

    def __add__(self, other):
        """叠加两个分布参数 (假设独立性，方差相加)"""
        if not isinstance(other, SDCParams):
            if isinstance(other, (int, float)):
                return SDCParams(self.mean + other, self.variance)
            raise TypeError("Can only add SDCParams objects or scalars")
        return SDCParams(
            self.mean + other.mean,
            self.variance + other.variance
        )

    def __mul__(self, scalar):
        """缩放分布参数 (均值线性缩放，方差按平方缩放)"""
        if not isinstance(scalar, (int, float)):
            raise TypeError("Can only multiply SDCParams by a scalar")
        return SDCParams(
            self.mean * scalar,
            self.variance * (scalar ** 2)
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


# === SDC 动态参数配置 (5类注意力聚类标签) ===
highly_focused_weight = 3.0
focused_weight = 1.5
intermediate_weight = 0.0
diffuse_weight = -1.0
balanced_weight = -3.0

ATTENTION_WEIGHTS = {
    'Highly Focused': highly_focused_weight,
    'Focused': focused_weight,
    'Intermediate': intermediate_weight,
    'Diffuse': diffuse_weight,
    'Balanced': balanced_weight
}

# 必需的5个注意力比率列名
ATTENTION_RATE_COLUMNS = list(ATTENTION_WEIGHTS.keys())
DEFAULT_RATE_VALUE = 1.0 / len(ATTENTION_RATE_COLUMNS) # 0.2

# === 操作类型系数配置 (保持不变) ===
OP_COEFFICIENTS = {
    "softmax": 5.0,
    "exp": 12.0,
    "rope": 8.0
}

OP_COLUMNS = ["add", "sub", "mul", "div", "exp", "softmax", "rope"]

# === 模块权重配置 (保持不变) ===
residual_weight = 0.6
layernorm_weight_default = 0.7
layernorm_weight_t5 = 0.8

# === 任务/模型特定调整因子 (保持不变) ===
CODEBERT_PRETRAIN_MASKING_RATE = 0.85
CODEBERT_UNMASKED_RATIO = 0.8 * CODEBERT_PRETRAIN_MASKING_RATE

ROBERTA_NUM_CLASSES = 2
ROBERTA_LAST_LAYER_REDUCTION_FACTOR = 1.0 - 1.0 / ROBERTA_NUM_CLASSES


# === 动态加载Attention模式 (更新为5类) ===
def load_layer_rates(file_path):
    """加载 Attention 模式文件，必须包含 layer 和 5个注意力比率列"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"未找到 Attention 模式文件: {file_path}")

    try:
        if file_path.lower().endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
    except Exception as e:
        raise IOError(f"读取 Attention 模式文件 {file_path} 时发生错误: {e}")

    required_columns = ['layer'] + ATTENTION_RATE_COLUMNS
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Attention 模式文件 {file_path} 缺失必要列: {missing_cols}")

    layer_rates = {}
    for _, row in df.iterrows():
        try:
            if pd.isna(row['layer']):
                continue
            layer_num = int(row['layer'])
            
            # 提取5个比率
            rates = [float(row[col]) for col in ATTENTION_RATE_COLUMNS]
            
            total = sum(rates)
            if total == 0:
                # 默认平均分配 (1/5)
                layer_rates[layer_num] = tuple([DEFAULT_RATE_VALUE] * len(ATTENTION_RATE_COLUMNS))
            else:
                # 归一化
                layer_rates[layer_num] = tuple(r / total for r in rates)
        except Exception as e:
            print(f"处理层 {row.get('layer', '未知')} 时出错: {str(e)}")
    return layer_rates


# === 动态参数计算 (返回 SDCParams, 更新为5类) ===
def calculate_sdc_base(layer_rates: Tuple[float, float, float, float, float]):
    """与论文 Eq.(6)-(7) 对齐：返回 SDC_base,l 的均值与方差（SDCParams）"""
    
    # 确保输入的比率数量与权重数量匹配
    if len(layer_rates) != len(ATTENTION_RATE_COLUMNS):
        # 如果上层调用者传递了错误的元组长度，在这里抛出错误，或使用默认值
        pass

    # 归一化 (虽然 load_layer_rates 已归一化，但这里进行二次检查)
    current_total = sum(layer_rates)
    if not np.isclose(current_total, 1.0) and current_total > 0:
        rates = [r / current_total for r in layer_rates]
    elif current_total == 0:
        rates = [DEFAULT_RATE_VALUE] * len(ATTENTION_RATE_COLUMNS)
    else:
        rates = list(layer_rates)

    scaling_factor = 1.0 / 64.0
    
    # --- 均值计算 ---
    weights_list = list(ATTENTION_WEIGHTS.values())
    weighted_sum = sum(w * r for w, r in zip(weights_list, rates))
    mean = scaling_factor * abs(weighted_sum)

    # --- 方差计算 ---
    rates_array = np.array(rates)
    # 多项分布的协方差矩阵: 对角线 p_i(1-p_i)，非对角线 -p_i p_j
    cov_matrix = np.diag(rates_array * (1 - rates_array)) - np.outer(rates_array, rates_array)
    
    weights = np.array(weights_list) * scaling_factor
    # 方差计算: Var(Y) = w^T * Cov(R) * w
    variance = weights.T @ cov_matrix @ weights
    variance = max(variance, 0.0)

    return SDCParams(mean, variance)


# === 修复 calculate_component_raw: 返回均值贡献、方差贡献和操作次数 ===
def calculate_component_raw(row, sdc_base: SDCParams):
    """
    计算并返回模块中每个操作的 SDC 贡献参数 (均值/方差)。
    注意：传入的 layer_rates 已经被 calculate_layer_sdc 转换为 sdc_base 对象
    返回: [(mean_contrib, variance_contrib, N_o), ...]
    """
    op_params = []
    
    # 模块缩放因子 (如果模块是 FFN)
    module_scale = 1.3 if "FFN" in str(row.get("Component", "")) else 1.0

    for op in OP_COLUMNS:
        N_o = float(row.get(op, 0)) if isinstance(row.get(op, 0), (int, float, np.number)) else 0.0
        if N_o <= 0:
            continue
        
        # SDC 操作系数 (s)
        s = OP_COEFFICIENTS.get(op, 1.0)
        
        # 总缩放因子 (包括 FFN 缩放)
        total_scale = s * module_scale

        # 均值贡献: mu_o = sdc_base.mean * total_scale
        mean_contrib = sdc_base.mean * total_scale
        
        # 方差贡献: sigma_o^2 = sdc_base.variance * total_scale^2
        variance_contrib = sdc_base.variance * (total_scale ** 2)
        
        # 返回三元组: (均值贡献, 方差贡献, 操作次数)
        op_params.append((mean_contrib, variance_contrib, N_o))
        
    return op_params

# === 修复 calculate_layer_sdc: 正确累积均值和方差 ===
def calculate_layer_sdc(layer_df, layer_num, model_type, layer_rates):
    try:
        # 步骤 1: 获取 SDC_base,l，其中包含非零方差
        sdc_base = calculate_sdc_base(layer_rates) 
        
        depth_weight = 1 + 0.02 * layer_num
        ln_weight = layernorm_weight_t5 if model_type == "T5" else layernorm_weight_default
        
        # 计算总操作数用于加权 (Normalization factor)
        total_ops = sum(layer_df[op].sum() for op in OP_COLUMNS)
        if total_ops == 0:
            return SDCParams(0.0, 0.0)

        # 累积层的总 SDC 参数
        total_layer_sdc_mean = 0.0
        total_layer_sdc_variance = 0.0

        for _, row in layer_df.iterrows():
            # 步骤 2: 获取模块中每个操作的 (均值贡献, 方差贡献, 操作次数)
            op_params = calculate_component_raw(row, sdc_base)
            
            if not op_params:
                continue
            
            # --- 模块 SDC 的计算 ---
            
            # 1. 模块 SDC 均值 (mu_m): 
            # 均值是所有操作均值贡献的加权和 (权重 N_o / total_ops)
            mu_m = sum(mean_c * (N_o / total_ops) for mean_c, _, N_o in op_params)
            
            # 2. 模块 SDC 方差 (sigma_m^2):
            # 模块方差是所有操作方差贡献的加权和 (权重 N_o / total_ops)
            sigma_m_sq = sum(variance_c * (N_o / total_ops) for _, variance_c, N_o in op_params)
            
            # --- 步骤 3: 累加到 Layer SDC ---
            
            # 模块权重 (Alpha)
            name = str(row.get("Component", ""))
            alpha = depth_weight
            if "Attention" in name or "FFN" in name:
                alpha = ln_weight * residual_weight * depth_weight

            # 累加均值 (线性叠加)
            total_layer_sdc_mean += mu_m * alpha
            
            # 累加方差 (方差按平方缩放后相加: Var(alpha*X) = alpha^2 * Var(X))
            total_layer_sdc_variance += sigma_m_sq * (alpha ** 2)

        return SDCParams(total_layer_sdc_mean, total_layer_sdc_variance)
    
    except Exception as e:
        print(f"层 {layer_num} 错误: {e}")
        traceback.print_exc()
        return SDCParams(0.0, 0.0)


# === 任务标量 τ_task (保持不变) ===
def compute_tau_task(model_type, max_layer_num=None):
    if model_type == "CodeBert":
        return CODEBERT_UNMASKED_RATIO
    if model_type == "Roberta":
        return ROBERTA_LAST_LAYER_REDUCTION_FACTOR
    return 1.0


# === 主预测函数 (保持不变) ===
def predict_model_sdc_with_variance(file_path, layer_rates_dict, confidence_level):
    try:
        df = pd.read_excel(file_path)
        # 必须检查 OP_COLUMNS，因为 ATTENTION_RATE_COLUMNS 在另一个文件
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

        # 默认使用5分类的平均值作为后备（0.2, 0.2, 0.2, 0.2, 0.2）
        default_layer_rates = tuple([DEFAULT_RATE_VALUE] * len(ATTENTION_RATE_COLUMNS))

        for layer_num in sorted(df['LayerNum'].unique()):
            if layer_num == -1:
                continue

            layer_df = df[df['LayerNum'] == layer_num].copy()
            layer_ops = layer_df["total_ops"].sum()
            layer_input = layer_df["input_size"].sum()

            if layer_ops == 0:
                continue

            layer_rates = layer_rates_dict.get(layer_num, default_layer_rates)
            # 检查比率数量是否正确
            if len(layer_rates) != len(ATTENTION_RATE_COLUMNS):
                 layer_rates = default_layer_rates
                 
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


# === 主程序 (保持不变) ===
if __name__ == "__main__":
    start_time = time.time()
    SUPPORTED_MODELS = ["PubMedBert", "CodeBert", "Roberta", "T5encoder", "T5decoder", "GPT2", "Bert-Small", "Bert-Medium", "Bert-Base"]
    CONFIDENCE_LEVEL = 0.95

    INPUT_ATTENTION_BASE_DIR = "./model_attention5/"
    INPUT_OPS_BASE_DIR = "./model_processing/"
    OUTPUT_ESTIMATION_DIR = "./model_estimation5/"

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
            # 注意：文件名我保持了您输入的版本，如果有需要请在本地运行前检查文件名是否正确
            attention_file = f"{model_name}_input_{i}_attention_kmeans_5_per_layer.xlsx"  
            ops_file = f"{model_name}_input_{i}_detailed_ops.xlsx"

            attention_path = os.path.join(model_attention_dir, attention_file)
            ops_path = os.path.join(model_ops_dir, ops_file)

            print(f"\n处理输入 {i}...")
            try:
                print(f"  加载 Attention 模式: {attention_path}")
                layer_rates = load_layer_rates(attention_path) 

                if not os.path.exists(ops_path):
                    raise FileNotFoundError(f"操作统计文件不存在: {ops_path}")

                print(f"  分析操作统计: {ops_path}")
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
                traceback.print_exc()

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