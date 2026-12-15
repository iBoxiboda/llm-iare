import os
import pandas as pd
import numpy as np
import math
from typing import Callable, Dict, List, Optional, Tuple, Union
from scipy.stats import norm
import traceback
import time

# ==================== 模型选择配置 ====================

# Supported model list with short names (total 15 models x 2 fine-tuning objectives = 30 scenarios)
SUPPORTED_MODELS = [
    "Bert_base_sr", "Bert_medium_sr", "Bert_small_sr",
    "Bert_base_mlm", "Bert_medium_mlm", "Bert_small_mlm",
    "Bert_base_fc", "Bert_medium_fc", "Bert_small_fc",
    "Bert_base_ascii", "Bert_medium_ascii", "Bert_small_ascii",
    "Bert_base_rand", "Bert_medium_rand", "Bert_small_rand",
]

# Mapping from full short name to size category name for ops file lookup
model_short_to_size_mapping = {
    "Bert_base_sr": "Bert_base",
    "Bert_medium_sr": "Bert_medium",
    "Bert_small_sr": "Bert_small",
    "Bert_base_mlm": "Bert_base",
    "Bert_medium_mlm": "Bert_medium",
    "Bert_small_mlm": "Bert_small",
    "Bert_base_fc": "Bert_base",
    "Bert_medium_fc": "Bert_medium",
    "Bert_small_fc": "Bert_small",
    "Bert_base_ascii": "Bert_base",
    "Bert_medium_ascii": "Bert_medium",
    "Bert_small_ascii": "Bert_small",
    "Bert_base_rand": "Bert_base",
    "Bert_medium_rand": "Bert_medium",
    "Bert_small_rand": "Bert_small",
}

# ==================== 概率分布建模 ====================
class SDCParams:
    """Encapsulates mean and variance for SDC parameters"""
    def __init__(self, mean=0, variance=0):
        self.mean = mean
        self.variance = max(variance, 0.0) # Ensure variance is non-negative

    @property
    def std(self):
        return np.sqrt(max(self.variance, 0.0)) # Ensure sqrt is applied to non-negative value

    def __add__(self, other):
        """Adds two distribution parameters (assuming independence, variances add)"""
        if not isinstance(other, SDCParams):
            if isinstance(other, (int, float)):
                return SDCParams(self.mean + other, self.variance) # Adding a scalar only affects the mean
            raise TypeError("Can only add SDCParams objects or scalars")
        return SDCParams(
            self.mean + other.mean,
            self.variance + other.variance # Add means and variances
        )

    def __mul__(self, scalar):
        """Scales distribution parameters (mean scales linearly, variance by square)"""
        if not isinstance(scalar, (int, float)):
            raise TypeError("Can only multiply SDCParams by a scalar")
        return SDCParams(
            self.mean * scalar,
            self.variance * (scalar ** 2) # Scaling affects mean linearly and variance by scalar squared
        )

    def confidence_interval(self, confidence=0.95):
        """Calculates confidence interval (assuming approximate normal distribution)"""
        if self.variance <= 1e-12: # If variance is zero or very close to zero
            return (self.mean, self.mean)

        try:
            z_score = norm.ppf((1 + confidence) / 2) # Calculate the z-score
            margin = z_score * self.std # Calculate the margin of error
            return (self.mean - margin, self.mean + margin) # Return the confidence interval
        except Exception as e:
            print(f"警告: 计算置信区间时出错 - {e}. 返回 NaN 区间.")
            return (np.nan, np.nan)


# ==================== SDC 动态参数配置 ====================
# --- MODIFICATION: Updated for 4 attention patterns ---
# Weights for different attention patterns based on assumed SDC sensitivity
# Assuming new pattern names are 'cluster_0', 'cluster_1', 'cluster_2', 'cluster_3'
# You will need to define appropriate weights for these new categories.
# For demonstration, I'll assign arbitrary weights. Adjust these based on your understanding of the new clusters.
ATTENTION_PATTERN_WEIGHTS = {
    '0': 2,  # Example weight for cluster 0 (e.g., highly concentrated)
    '1': 0,  # Example weight for cluster 1
    '2': -0.5,  # Example weight for cluster 2
    '3': -2, # Example weight for cluster 3 (e.g., highly dispersed)
}
# --- END MODIFICATION ---

# ==================== 操作类型系数配置 ====================
# Coefficients for different operation types based on assumed SDC sensitivity
OP_COEFFICIENTS = {
    "softmax": 5.0,
    "exp": 12.0,
    "rope": 8.0,
    # Default coefficient for other operations is 1.0
}

# List of operation columns expected in the ops file
OP_COLUMNS = ["add", "sub", "mul", "div", "exp", "softmax", "rope"]

# ==================== 模块权重配置 ====================
# Weights for architectural components
residual_weight = 0.72
layernorm_weight_default = 0.59
layernorm_weight_t5 = 0.92

# ==================== 任务/模型特定调整因子 (基于任务特性) ====================
# Original adjustments for specific model types (CodeBert, Roberta)
CODEBERT_PRETRAIN_MASKING_RATE = 0.2
CODEBERT_UNMASKED_RATIO = 1.0 - CODEBERT_PRETRAIN_MASKING_RATE

ROBERTA_NUM_CLASSES = 2
ROBERTA_LAST_LAYER_REDUCTION_FACTOR = 1.0 - 1.0 / ROBERTA_NUM_CLASSES

# --- RQ3 Based Adjustment Factors ---
# Factors derived from the paper's RQ3 findings on Fine-tuning Objective and Size
# These factors represent the multiplier relative to a baseline (e.g., Fill-mask)
# Keys are Fine-tuning Objective ('QA' or 'Fill-mask') and Model Size ('Small', 'Medium', 'Base')
RQ3_ADJUSTMENT_FACTORS = {
    'QA': {
        'Small': 1.0,
        'Medium': 1.0,
        'Base': 1.0,
    },
    'Fill-mask': {
        'Small': 0.5, # Baseline
        'Medium': 0.8, # Baseline
        'Base': 0.9, # Baseline
    }
}

# Define supported fine-tuning objectives for user selection
SUPPORTED_FINE_TUNING_OBJECTIVES = ["QA", "Fill-mask"]

# ==================== Helper Function to Parse Model Name ====================
def parse_model_name(model_name_str: str) -> Tuple[str, str]:
    """Parses the full model name string into size and task type (pre-training objective)."""
    parts = model_name_str.split('_')
    if len(parts) != 3 or parts[0].lower() != 'bert':
        raise ValueError(f"Invalid model name format: {model_name_str}. Expected format 'Bert_<size>_<task_type>'.")

    size = parts[1].capitalize()
    task_type = parts[2].lower()

    valid_sizes = ['Base', 'Medium', 'Small']
    valid_task_types = ['sr', 'mlm', 'fc', 'ascii', 'rand']
    if size not in valid_sizes:
        print(f"警告: 未知的模型大小 '{size}' 从名称 '{model_name_str}' 中解析。")
    if task_type not in valid_task_types:
        print(f"警告: 未知的任务类型 '{task_type}' 从名称 '{model_name_str}' 中解析。")

    return size, task_type

# ==================== 动态加载Attention模式 ====================
# --- MODIFICATION: Updated load_layer_rates for 4 categories ---
def load_layer_rates(file_path: str, n_clusters: int = 4) -> Dict[int, Tuple[float, ...]]:
    """
    Loads Attention pattern data per layer from an Excel file,
    expecting n_clusters number of rate columns.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"未找到 Attention 模式文件: {file_path}"
        )

    try:
        df = pd.read_excel(file_path, sheet_name="Per Layer Patterns")
    except FileNotFoundError:
        raise FileNotFoundError(f"Attention 模式文件 {file_path} 中未找到 'Per Layer Patterns' 工作表。")
    except Exception as e:
        raise IOError(f"读取 Attention 模式文件 {file_path} 时发生错误: {e}")

    # Dynamically determine expected rate columns based on n_clusters
    expected_rate_cols = [f'{i}_rate' for i in range(n_clusters)]
    required_base_cols = ['layer'] + expected_rate_cols

    missing_exact_cols = [col for col in required_base_cols if col not in df.columns]

    if missing_exact_cols:
        rate_cols_found = [col for col in df.columns if col.endswith('_rate')]
        if len(rate_cols_found) >= n_clusters and 'layer' in df.columns:
            print(f"警告: Attention 模式文件 {file_path} 缺少标准率列名 ({expected_rate_cols})。使用找到的以 '_rate' 结尾的列: {rate_cols_found[:n_clusters]}")
            col_mapping = {rate_cols_found[i]: f'{i}_rate' for i in range(n_clusters)}
            df = df.rename(columns=col_mapping)
            missing_cols_after_rename = [col for col in expected_rate_cols if col not in df.columns]
            if missing_cols_after_rename:
                raise ValueError(f"Attention 模式文件 {file_path} 格式不符。需要 'layer' 和 {n_clusters} 个以 '_rate' 结尾的列，或标准列名。重命名后仍缺失: {missing_cols_after_rename}")
        else:
            raise ValueError(f"Attention 模式文件 {file_path} 格式不符。需要 'layer' 和 {n_clusters} 个以 '_rate' 结尾的列，或标准列名。缺失: {missing_exact_cols}")

    layer_rates = {}
    for _, row in df.iterrows():
        try:
            if pd.isna(row['layer']):
                continue
            try:
                layer_num = int(row['layer'])
            except (ValueError, TypeError):
                print(f"警告: Attention模式文件 {file_path} 中发现无效的层编号 '{row['layer']}'。跳过该行。")
                continue

            # Extract rates for n_clusters dynamically
            rates = [row.get(f'{i}_rate', 0) for i in range(n_clusters)]
            rates = [r if isinstance(r, (int, float)) else 0 for r in rates]

            total = sum(rates)

            if total > 0 and not np.isclose(total, 1.0):
                if np.isclose(total, 100.0): # If rates are percentages (sum to 100)
                    layer_rates[layer_num] = tuple(r / 100.0 for r in rates)
                elif total > 1e-9: # If sum is not 1 but not zero, normalize
                    layer_rates[layer_num] = tuple(r / total for r in rates)
                else: # Sum is too small, use default equal distribution
                    layer_rates[layer_num] = tuple(1/n_clusters for _ in range(n_clusters))
            elif total == 0: # Sum is zero, use default equal distribution
                layer_rates[layer_num] = tuple(1/n_clusters for _ in range(n_clusters))
            else: # Sum is already 1.0
                layer_rates[layer_num] = tuple(rates)

        except Exception as e:
            layer_id_str = row.get('layer', '未知')
            print(f"警告: 处理 Attention模式文件 {file_path} 中的层 {layer_id_str} 时出错: {str(e)}. 该层将使用默认等概率分布.")
            try:
                layer_num = int(row.get('layer', -1))
                if layer_num != -1:
                    layer_rates[layer_num] = tuple(1/n_clusters for _ in range(n_clusters))
            except (ValueError, TypeError):
                pass

    if not layer_rates:
        print(f"警告: Attention模式文件 {file_path} 未能加载任何有效的层数据.")

    return layer_rates
# --- END MODIFICATION ---

# ==================== 动态参数计算 (返回 SDCParams) ====================
# --- MODIFICATION: Updated calculate_sdc_base for 4 categories ---
def calculate_sdc_base(layer_rates_tuple: Tuple[float, ...]) -> SDCParams:
    """Calculates base SDC mean and variance based on Attention pattern rates."""
    n_clusters = len(layer_rates_tuple)
    if n_clusters != len(ATTENTION_PATTERN_WEIGHTS):
        raise ValueError(f"Attention pattern rates tuple length ({n_clusters}) does not match ATTENTION_PATTERN_WEIGHTS count ({len(ATTENTION_PATTERN_WEIGHTS)}).")

    scaling_factor = 1.0 / 64.0 # Original scaling factor

    # Convert pattern weights to a numpy array, ensuring order matches the rates tuple
    weights = np.array([ATTENTION_PATTERN_WEIGHTS[str(i)] for i in range(n_clusters)])
    rates = np.array(layer_rates_tuple)

    # Normalize rates if they don't sum to 1.0 (should ideally be done in load_layer_rates)
    current_total = np.sum(rates)
    if not np.isclose(current_total, 1.0) and current_total > 1e-9:
        rates = rates / current_total
    elif current_total <= 1e-9: # Handle cases where sum is zero or very small
        rates = np.array([1/n_clusters] * n_clusters)

    weighted_sum = np.dot(weights, rates)
    mean = scaling_factor * abs(weighted_sum)

    # Calculate covariance matrix for multinomial distribution
    # Cov(Xi, Xj) = -ni * nj if i != j
    # Var(Xi) = ni * (1 - ni)
    cov_matrix = np.diag(rates) - np.outer(rates, rates) # This is the covariance matrix for proportions

    # Variance of the weighted sum: Var(sum(w_i * X_i)) = w.T @ Cov(X) @ w
    variance_before_scaling = weights.T @ cov_matrix @ weights
    variance = variance_before_scaling * (scaling_factor ** 2)

    variance = max(variance, 0.0)

    return SDCParams(mean, variance)
# --- END MODIFICATION ---

# ==================== 核心计算函数 (返回 SDCParams) ====================
# --- MODIFICATION: Updated calculate_component_sdc for dynamic rate tuple length ---
def calculate_component_sdc(row: pd.Series, layer_rates_tuple: Tuple[float, ...]) -> SDCParams:
    """Calculates component-level SDC distribution."""
    try:
        sdc_base = calculate_sdc_base(layer_rates_tuple)

        base_ops = ['add', 'sub', 'mul', 'div']
        special_ops_keys = OP_COEFFICIENTS.keys()
        all_relevant_ops = base_ops + list(special_ops_keys)

        weighted_ops_sum = 0.0

        for op in all_relevant_ops:
            op_count = max(0.0, row.get(op, 0.0) if isinstance(row.get(op, 0.0), (int, float)) else 0.0)
            sensitivity = OP_COEFFICIENTS.get(op, 1.0)
            weighted_ops_sum += op_count * sensitivity

        if weighted_ops_sum == 0:
            return SDCParams(0, 0)

        component_sdc_params = sdc_base * weighted_ops_sum

        if "FFN" in row.get("Component", ""):
            ffn_adjustment_factor = 1.42
            component_sdc_params *= ffn_adjustment_factor

        return component_sdc_params

    except KeyError as e:
        raise KeyError(f"计算组件SDC时缺失必要列 {e}")
    except Exception as e:
        comp_name = row.get("Component", "未知组件")
        layer_name = row.get("LayerNum", "未知层")
        print(f"警告: 计算组件 {comp_name} (层 {layer_name}) 的SDC时出错: {str(e)}. 返回 SDCParams(0, 0).")
        return SDCParams(0, 0)
# --- END MODIFICATION ---

# ==================== 分层计算模块 (返回 SDCParams) ====================
# --- MODIFICATION: Updated calculate_layer_sdc for dynamic rate tuple length ---
def calculate_layer_sdc(
    layer_df: pd.DataFrame,
    layer_num: int,
    model_type: str,
    layer_rates_dict: Dict[int, Tuple[float, ...]], # Now a tuple of dynamic length
    model_size: str,
    task_type: str,
    n_clusters: int = 4 # Pass n_clusters here for default
) -> SDCParams:
    """Calculates layer-level SDC distribution by aggregating component contributions."""
    try:
        if layer_num not in layer_rates_dict:
            # If layer rates are missing, use an equal distribution for n_clusters
            current_layer_rates = tuple(1/n_clusters for _ in range(n_clusters))
        else:
            current_layer_rates = layer_rates_dict[layer_num]

        # Apply RQ3 finding: Bert-Random size invariance via depth weight
        if task_type == 'rand':
            depth_weight = 1.0
        else:
            depth_weight = 1 + 0.027 * layer_num

        layernorm_weight = layernorm_weight_t5 if model_type == "T5" else layernorm_weight_default

        total_layer_params = SDCParams()

        for _, row in layer_df.iterrows():
            comp_params = calculate_component_sdc(row, current_layer_rates)
            scaling_factor = depth_weight

            if "Attention" in row.get("Component", "") or "FFN" in row.get("Component", ""):
                scaling_factor *= layernorm_weight * residual_weight

            scaled_comp_params = comp_params * scaling_factor
            total_layer_params += scaled_comp_params

        return total_layer_params

    except Exception as e:
        print(f"警告: 第{layer_num}层计算错误: {e}. 返回 SDCParams(0, 0).")
        traceback.print_exc()
        return SDCParams(0, 0)
# --- END MODIFICATION ---

# ==================== 主预测函数 (返回 SDCParams - Weighted Sum) ====================
# --- MODIFICATION: Updated predict_model_sdc_with_variance to pass n_clusters ---
def predict_model_sdc_with_variance(
    ops_file_path: str,
    layer_rates_dict: Dict[int, Tuple[float, ...]],
    confidence_level: float,
    model_name_full: str,
    fine_tuning_objective: str,
    n_clusters: int = 4 # Pass n_clusters to the prediction function
) -> Optional[SDCParams]:
    """Predicts model-level SDC with variance, applying RQ3 adjustments."""
    try:
        df = pd.read_excel(ops_file_path)

        essential_cols = ["ModelType", "LayerNum", "Component", "hidden_size", "token", "batch_size"] + OP_COLUMNS
        missing_cols = [col for col in essential_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"操作统计文件 {ops_file_path} 缺失必要列: {missing_cols}. 需要的列包括: {essential_cols}")

        if 'ModelType' not in df.columns or df['ModelType'].empty or pd.isna(df['ModelType'].iloc[0]):
            raise ValueError(f"操作统计文件 {ops_file_path} 未包含有效的 'ModelType' 列.")
        model_type_from_ops = df["ModelType"].iloc[0]

        try:
            model_size, task_type = parse_model_name(model_name_full)
            print(f"  Parsed Model: Size={model_size}, Pre-training Task Type={task_type}")
        except ValueError as e:
            print(f"❌ 无法从模型名称 '{model_name_full}' 解析大小和预训练任务类型: {e}. Bert-Random 深度权重调整将无法应用。")
            model_size, task_type = None, None

        df['LayerNum'] = pd.to_numeric(df['LayerNum'], errors='coerce').fillna(-1).astype(int)
        cols_to_numeric = OP_COLUMNS + ["hidden_size", "token", "batch_size"]
        for col in cols_to_numeric:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df["total_ops"] = df[OP_COLUMNS].sum(axis=1)
        total_model_ops = df["total_ops"].sum()

        df["input_size"] = df["batch_size"] * df["token"] * df["hidden_size"]
        total_input_size = df["input_size"].sum()

        max_layer_num = df['LayerNum'].max()

        total_model_sdc_weighted_sum = SDCParams()

        if df.empty or total_input_size == 0:
            print(f"警告: 操作统计文件 {ops_file_path} 为空、无法解析或总输入大小为零。返回 SDCParams(0, 0).")
            return SDCParams(0, 0)

        layer_nums_to_process = sorted(df[df['LayerNum'] != -1]['LayerNum'].unique())

        if not layer_nums_to_process:
            print(f"警告: 操作统计文件 {ops_file_path} 未包含任何有效的层数据 (LayerNum > -1). 返回 SDCParams(0, 0).")
            return SDCParams(0, 0)

        for layer_num in layer_nums_to_process:
            layer_df = df[df['LayerNum'] == layer_num].copy()

            layer_ops = layer_df["total_ops"].sum()
            layer_input = layer_df["input_size"].sum()

            if layer_ops == 0 or layer_input == 0:
                print(f"警告: 层 {layer_num} 在 {ops_file_path} 中操作数或输入大小为零，跳过该层.")
                continue

            # Pass n_clusters to calculate_layer_sdc
            layer_params_total_contribution = calculate_layer_sdc(
                layer_df, layer_num, model_type_from_ops, layer_rates_dict, model_size, task_type, n_clusters
            )

            if layer_ops > 0:
                layer_average_sdc_params_per_op = layer_params_total_contribution * (1.0 / layer_ops)
            else:
                layer_average_sdc_params_per_op = SDCParams(0,0)

            input_ratio = layer_input / total_input_size if total_input_size > 0 else 0.0

            weighted_layer_params = layer_average_sdc_params_per_op * input_ratio

            # Apply Original Task-Specific Adjustments (CodeBert, Roberta)
            adjusted_weighted_layer_params = weighted_layer_params

            if model_type_from_ops == "CodeBert":
                adjusted_weighted_layer_params *= CODEBERT_UNMASKED_RATIO
            elif model_type_from_ops == "Roberta" and layer_num == max_layer_num:
                adjusted_weighted_layer_params *= ROBERTA_LAST_LAYER_REDUCTION_FACTOR

            total_model_sdc_weighted_sum += adjusted_weighted_layer_params

        # Apply RQ3 Fine-tuning Objective and Size Adjustment
        final_adjustment_factor = 1.0

        if model_size and fine_tuning_objective in RQ3_ADJUSTMENT_FACTORS:
            try:
                final_adjustment_factor = RQ3_ADJUSTMENT_FACTORS[fine_tuning_objective][model_size]
                print(f"  Applying RQ3 adjustment factor: {final_adjustment_factor} (Fine-tuning: {fine_tuning_objective}, Size: {model_size})")
            except KeyError:
                print(f"警告: 未找到 Fine-tuning '{fine_tuning_objective}' 和 Size '{model_size}' 对应的 RQ3 调整因子。使用默认因子 1.0。")
                final_adjustment_factor = 1.0
        elif fine_tuning_objective not in RQ3_ADJUSTMENT_FACTORS:
            print(f"警告: 未知的微调目标 '{fine_tuning_objective}'。无法应用 RQ3 调整因子。使用默认因子 1.0。")
            final_adjustment_factor = 1.0
        elif not model_size:
            print(f"警告: 无法解析模型大小。无法应用 RQ3 调整因子。使用默认因子 1.0。")
            final_adjustment_factor = 1.0

        final_predicted_sdc_params = total_model_sdc_weighted_sum * final_adjustment_factor

        return final_predicted_sdc_params

    except FileNotFoundError as e:
        print(f"❌ 文件未找到错误: {str(e)}")
        return None
    except pd.errors.EmptyDataError:
        print(f"❌ 文件读取错误: 操作统计文件 {ops_file_path} 为空。")
        return None
    except ValueError as e:
        print(f"❌ 数据验证错误 ({ops_file_path}): {str(e)}")
        return None
    except IOError as e:
        print(f"❌ 文件读取错误 ({ops_file_path}): {str(e)}")
        return None
    except KeyError as e:
        print(f"❌ 数据列错误 ({ops_file_path}): 缺失期望的列 - {str(e)}")
        return None
    except Exception as e:
        print(f"❌ 预测失败发生未预料错误 ({ops_file_path}): {str(e)}")
        traceback.print_exc()
        return None
# --- END MODIFICATION ---

# ==================== 主程序 ====================
if __name__ == "__main__":
    start_time = time.time()
    CONFIDENCE_LEVEL = 0.95
    NUM_CLUSTERS = 4 # Define the number of clusters here

    INPUT_ATTENTION_BASE_DIR = "./model_attention4/"
    INPUT_OPS_BASE_DIR = "./model_processing/"
    OUTPUT_ESTIMATION_DIR = "./model_estimation4/"

    if not os.path.exists(OUTPUT_ESTIMATION_DIR):
        os.makedirs(OUTPUT_ESTIMATION_DIR)
        print(f"创建输出目录: {OUTPUT_ESTIMATION_DIR}")

    # --- MODIFICATION: Loop through all models and fine-tuning objectives ---
    all_combined_results = [] # To store results for all models and objectives

    # Iterate through each model
    for model_name_full in SUPPORTED_MODELS:
        size_model_name = model_short_to_size_mapping.get(model_name_full)
        if size_model_name is None:
            print(f"❌ 警告: 未找到模型短名称 '{model_name_full}' 对应的大小类别映射，跳过此模型。")
            continue

        model_attention_results_dir = os.path.join(INPUT_ATTENTION_BASE_DIR, f"{model_name_full}_attention_analysis_results/")
        model_ops_details_dir = os.path.join(INPUT_OPS_BASE_DIR, f"{size_model_name}_detailed_ops/")

        # Iterate through each fine-tuning objective for the current model
        for fine_tuning_objective in SUPPORTED_FINE_TUNING_OBJECTIVES:
            print(f"\n======== 开始处理模型: {model_name_full} (微调目标: {fine_tuning_objective}) ========")

            current_model_objective_results = [] # Store results for current model+objective combo

            NUM_INPUT_LINES_PROCESSED = 5 # Assuming 5 input files for each model
            print(f"--- 尝试处理 {model_name_full} 模型 ({fine_tuning_objective} 微调) 对应的前 {NUM_INPUT_LINES_PROCESSED} 个输入文件 ---")

            # For each model and objective, process the 5 input files
            for i in range(1, NUM_INPUT_LINES_PROCESSED + 1):
                # Construct attention file path with NUM_CLUSTERS in name
                attention_file_name = f"{model_name_full}_input_{i}_attention_kmeans_{NUM_CLUSTERS}_per_layer.xlsx"
                ops_file_name = f"{size_model_name}_input_{i}_detailed_ops.xlsx" # Ops file name remains the same

                attention_file_path = os.path.join(model_attention_results_dir, attention_file_name)
                ops_file_path = os.path.join(model_ops_details_dir, ops_file_name)

                print(f"\n处理输入 {i}...")
                print(f"  Attention文件: {attention_file_path}")
                print(f"  操作统计文件: {ops_file_path}")

                try:
                    print(f"  加载 Attention 模式数据...")
                    # Pass NUM_CLUSTERS to load_layer_rates
                    layer_rates = load_layer_rates(attention_file_path, n_clusters=NUM_CLUSTERS)
                    print(f"  ✅ Attention 模式数据加载成功.")

                    if not os.path.exists(ops_file_path):
                        raise FileNotFoundError(f"找不到操作统计文件: {ops_file_path}")

                    print(f"  正在分析操作统计文件并预测 SDC...")
                    # Pass NUM_CLUSTERS to predict_model_sdc_with_variance
                    weighted_total_sdc_params = predict_model_sdc_with_variance(
                        ops_file_path, layer_rates, CONFIDENCE_LEVEL, model_name_full, fine_tuning_objective, NUM_CLUSTERS
                    )

                    if weighted_total_sdc_params and isinstance(weighted_total_sdc_params, SDCParams):
                        ci_lower, ci_upper = weighted_total_sdc_params.confidence_interval(CONFIDENCE_LEVEL)

                        result_entry = {
                            'Model': model_name_full,
                            'Fine_Tuning_Objective': fine_tuning_objective,
                            'Input_Number': i,
                            'Predicted_SDC_Mean': weighted_total_sdc_params.mean,
                            'Predicted_SDC_Variance': weighted_total_sdc_params.variance,
                            'Predicted_SDC_Std': weighted_total_sdc_params.std,
                            f'SDC_{int(CONFIDENCE_LEVEL*100)}%_CI_Lower': ci_lower,
                            f'SDC_{int(CONFIDENCE_LEVEL*100)}%_CI_Upper': ci_upper
                        }
                        current_model_objective_results.append(result_entry)
                        all_combined_results.append(result_entry) # Add to overall results
                        print(f"  ✅ 输入 {i} SDC 分析和预测完成.")
                    else:
                        print(f"  ❌ 输入 {i} SDC 预测失败或返回无效结果，跳过。")

                except FileNotFoundError as e:
                    print(f"  ❌ 文件未找到错误，跳过输入 {i}: {str(e)}")
                except (ValueError, IOError, KeyError, pd.errors.EmptyDataError) as e:
                    print(f"  ❌ 文件读取、数据格式或验证错误，跳过输入 {i}: {str(e)}")
                except Exception as e:
                    print(f"  ❌ 处理输入 {i} 时发生未预料错误，跳过: {str(e)}")
                    traceback.print_exc()

            if current_model_objective_results:
                # Save individual Excel file for each model + objective combo
                output_estimation_path = os.path.join(OUTPUT_ESTIMATION_DIR, f"{model_name_full}_{fine_tuning_objective.replace('-', '_')}_estimation_sdc.xlsx")
                results_df = pd.DataFrame(current_model_objective_results)
                output_columns = [
                    'Input_Number',
                    'Predicted_SDC_Mean',
                    'Predicted_SDC_Variance',
                    'Predicted_SDC_Std',
                    f'SDC_{int(CONFIDENCE_LEVEL*100)}%_CI_Lower',
                    f'SDC_{int(CONFIDENCE_LEVEL*100)}%_CI_Upper'
                ]
                output_columns = [col for col in output_columns if col in results_df.columns]
                results_df[output_columns].to_excel(output_estimation_path, index=False)
                print(f"\n--- 模型 {model_name_full}, 微调目标 {fine_tuning_objective} 的 SDC 估算处理完毕 ---")
                print(f"✅ 结果已保存到: {output_estimation_path}")
            else:
                print(f"\n--- 模型 {model_name_full}, 微调目标 {fine_tuning_objective} 的 SDC 估算处理完毕 ---")
                print("❌ 未能成功分析或预测任何输入文件的 SDC，未生成单独的估算文件。")

    # Save a combined Excel file for all models and objectives
    if all_combined_results:
        combined_output_path = os.path.join(OUTPUT_ESTIMATION_DIR, f"All_Models_Kmeans_{NUM_CLUSTERS}_Combined_SDC_Estimation.xlsx")
        combined_df = pd.DataFrame(all_combined_results)
        combined_df.to_excel(combined_output_path, index=False)
        print(f"\n======== 所有模型 SDC 估算已完成! ========")
        print(f"✅ 所有模型和微调目标的合并 SDC 估算结果已保存到: {combined_output_path}")
    else:
        print("\n======== 所有模型 SDC 估算已完成! ========")
        print("❌ 未能成功分析或预测任何模型和微调目标的 SDC，未生成合并估算文件。请检查输入文件是否存在且格式正确。")

    end_time = time.time()
    print(f"程序总运行时间：{end_time - start_time:.4f} 秒")
