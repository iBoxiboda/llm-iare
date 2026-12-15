import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict
from scipy.stats import norm
import traceback
import time

# ==========================================
# 🛠️ 深度追踪配置 (Deep Trace Config)
# 默认只追踪第一个输入文件的第1层
# ==========================================
TRACE_CONFIG = {
    "enabled": True,
    "target_layer": 1,         # 追踪第 1 层
    "target_input": 1          # 追踪第 1 个输入文件 (input_1)
}

def print_header(title):
    if TRACE_CONFIG["enabled"]:
        print(f"\n{'='*20} {title} {'='*20}")

def print_row(step, param, formula, value, is_final=False, decimals=8):
    """打印表格行格式的追踪信息"""
    if TRACE_CONFIG["enabled"]:
        val_str = ""
        if isinstance(value, float):
            val_str = f"{value:,.{decimals}f}"
        elif isinstance(value, list) or isinstance(value, tuple):
            val_str = "[" + ", ".join([f"{v:.4f}" for v in value]) + "]"
        else:
            val_str = str(value)
        
        color = "\033[92m" if is_final else "\033[94m"
        print(f"[{step:<8}] {param:<30} | {formula:<50} | {color}{val_str}\033[0m")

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
focused_weight = 2.0
center_weight = 0.0
middle_weight = -0.5
balanced_weight = -2.0

# === 操作类型系数配置 ===
OP_COEFFICIENTS = {
    "softmax": 5.0,
    "exp": 12.0,
    "rope": 8.0,
    # 默认值
    "add": 1.0, "sub": 1.0, "mul": 1.0, "div": 1.0 
}

OP_COLUMNS = ["add", "sub", "mul", "div", "exp", "softmax", "rope"]

# === 模块权重配置 ===
residual_weight = 0.720
layernorm_weight_default = 0.590
layernorm_weight_t5 = 0.920
FFN_SCALE_FACTOR = 1.420 # FFN 放大系数

# === 任务特定调整因子 ===
CODEBERT_PRETRAIN_MASKING_RATE = 0.85
CODEBERT_UNMASKED_RATIO = 0.680 * CODEBERT_PRETRAIN_MASKING_RATE

ROBERTA_NUM_CLASSES = 2
ROBERTA_LAST_LAYER_REDUCTION_FACTOR = 1.0 - 1.0 / ROBERTA_NUM_CLASSES


# === 动态加载Attention模式 (强制要求列名一致) ===
def load_layer_rates(file_path):
    """加载 Attention 模式文件，必须包含列：layer, Focused_rate, center_rate, middle_rate, balanced_rate"""
    # 保持原逻辑不变...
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
        # 如果列名有空格，尝试strip
        df.columns = [c.strip() for c in df.columns]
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
                # 归一化比例
                layer_rates[layer_num] = tuple(r / total for r in rates)
        except Exception as e:
            print(f"处理层 {row.get('layer', '未知')} 时出错: {str(e)}")
    return layer_rates


# === 动态参数计算 (返回 SDCParams) ===
def calculate_sdc_base(layer_rates: Tuple[float, float, float, float], is_tracing: bool = False):
    """
    与论文 Eq.(6)-(7) 对齐：返回 SDC_base,l 的均值与方差（SDCParams）
    L1 运算级追踪：基础率计算
    """
    f_rate, c_rate, m_rate, b_rate = layer_rates
    
    # 归一化 (已在 load_layer_rates 中完成, 确保和为1)
    rates = [f_rate, c_rate, m_rate, b_rate]
    weights = [focused_weight, center_weight, middle_weight, balanced_weight]
    
    if is_tracing:
        print_header("LEVEL 1: OPERATION-LEVEL (BASE RATE)")
        print_row("L1.Patt", "Pattern Rates [f, c, m, b]", "Attention K-Means Result", rates, decimals=4)
        print_row("L1.Patt", "Pattern Weights", "[2.0, 0.0, -0.5, -2.0]", weights, decimals=1)

    scaling_factor = 1.0 / 64.0
    weighted_sum = sum(r * w for r, w in zip(rates, weights))

    # SDC 均值是绝对值
    mean = scaling_factor * abs(weighted_sum)
    
    if is_tracing:
        print_row("L1.Patt", "Weighted Score (S)", "Sum(rate * weight)", weighted_sum)
        print_row("L1.Base", "Scaling Factor", "1/64", scaling_factor)
        print_row("L1.Base", "Base Mean (mu_base)", "|S| * (1/64)", mean, is_final=True)

    # SDC 方差计算 
    rates_array = np.array(rates)
    cov_matrix = np.diag(rates_array * (1 - rates_array)) - np.outer(rates_array, rates_array)
    weights_scaled = np.array(weights) * scaling_factor
    
    # Var(SDC_base) = W_scaled^T * Cov * W_scaled
    variance = weights_scaled.T @ cov_matrix @ weights_scaled
    variance = max(variance, 0.0)

    if is_tracing:
        print_row("L1.Base", "Base Variance (sigma^2)", "W_scaled^T * Cov * W_scaled", variance, is_final=False, decimals=12)

    return SDCParams(mean, variance)


# === 辅助函数：计算模块的原始贡献 ===
def calculate_component_raw(row, sdc_base: SDCParams, is_tracing: bool, layer_num: int):
    """
    返回 (均值贡献, 方差贡献, N_o) 列表
    L1 运算级追踪：Op SDC (SDC_o)
    """
    op_contribs = []
    comp_name = str(row.get("Component", ""))
    
    # 模块缩放因子 (FFN)
    module_scale = FFN_SCALE_FACTOR if "FFN" in comp_name else 1.0

    if is_tracing and "FFN" in comp_name:
        print_row("L1.Op", f"FFN Scale ({comp_name})", f"Scale Factor (x{FFN_SCALE_FACTOR})", module_scale)
        print("-" * 80)
        print(f"{'OP':<8} | {'N_o':<15} | {'C_o (Base)':<10} | {'S (w/ scale)':<12} | {'SDC_o (Mean)'}")
        print("-" * 80)

    for op in OP_COLUMNS:
        N_o = float(row.get(op, 0)) if isinstance(row.get(op, 0), (int, float, np.number)) else 0.0
        if N_o <= 0:
            continue
        
        # SDC 操作系数 (s)
        s_base = OP_COEFFICIENTS.get(op, 1.0)
        s_final = s_base * module_scale
        
        # 均值贡献: mu_o = sdc_base.mean * s_final
        mean_contrib = sdc_base.mean * s_final
        
        # 方差贡献: sigma_o^2 = sdc_base.variance * s_final^2
        variance_contrib = sdc_base.variance * (s_final ** 2)
        
        op_contribs.append((mean_contrib, variance_contrib, N_o, op))

        if is_tracing and ("FFN" in comp_name or op in ["softmax", "mul"]): # 仅打印关键OP
             print(f"{op:<8} | {N_o:<15,.0f} | {s_base:<10.1f} | {s_final:<12.3f} | \033[94m{mean_contrib:.8f}\033[0m")
            
    if is_tracing and "FFN" in comp_name:
        print("-" * 80)

    return op_contribs

# === 替换 calculate_layer_sdc (修复方差计算) ===
def calculate_layer_sdc(layer_df: pd.DataFrame, layer_num: int, model_type: str, layer_rates: Tuple, is_tracing: bool = False):
    """
    计算单层的 SDC 参数 (SDC_l)
    L2 模块级追踪：W_inner 聚合
    L3 层级追踪：Alpha 缩放
    """
    try:
        sdc_base = calculate_sdc_base(layer_rates, is_tracing) # L1 Trace is inside
        
        # L3 Alpha 因子计算
        depth_weight = 1 + 0.027 * layer_num
        ln_weight = layernorm_weight_t5 if model_type == "T5" else layernorm_weight_default
        
        # 计算总操作数用于加权 (Normalization factor)
        total_ops = sum(layer_df[op].sum() for op in OP_COLUMNS)
        if total_ops == 0:
            return SDCParams(0.0, 0.0)
        
        if is_tracing:
            print_header("LEVEL 2/3: MODULE AGGREGATION & ALPHA SCALING")
            print_row("L2.Info", "Layer Total Ops (N_total)", "Sum(N_o)", int(total_ops))
            print_row("L3.Alpha", "Depth Factor (D)", f"1 + 0.027 * {layer_num}", depth_weight, decimals=4)
            print_row("L3.Alpha", "LN/Res Base (R*L)", f"{residual_weight} * {ln_weight}", residual_weight * ln_weight, decimals=4)
            print("-" * 120)
            print(f"{'Component':<25} | {'W_inner (N_m/N_total)':<20} | {'Raw SDC (mu_m)':<15} | {'Alpha (Desc)':<40} | {'Final Contrib'}")
            print("-" * 120)

        # 累积层的总 SDC 参数
        total_layer_sdc_mean = 0.0
        total_layer_sdc_variance = 0.0  

        for idx, row in layer_df.iterrows():
            # 获取模块中每个操作的 (均值贡献, 方差贡献, 操作次数, op_name)
            op_params = calculate_component_raw(row, sdc_base, is_tracing=False, layer_num=layer_num)
            
            name = str(row.get("Component", ""))
            N_m_total = sum(N_o for _, _, N_o, _ in op_params)
            
            # --- L2 模块 SDC 的计算 ---
            # 1. 模块 SDC 均值 (mu_m) = Sum( mu_o * (N_o / N_total) )
            mu_m = sum(mean_c * (N_o / total_ops) for mean_c, _, N_o, _ in op_params)
            
            # 2. 模块 SDC 方差 (sigma_m^2) = Sum( sigma_o^2 * (N_o / N_total)^2 ) -- 修正：方差公式应用W_inner作为缩放因子
            # 这里的 sigma_m_sq 实际上是 Var(SDC_m * W_inner) 的未加和部分, SDC_l 是各个模块的 SDC_m 的线性叠加
            # 最终方差计算在 L3 累加时完成。
            sigma_m_sq_raw = sdc_base.variance * sum( (s_final * N_o / total_ops)**2 for mean_c, variance_c, N_o, op in op_params for s_final in [OP_COEFFICIENTS.get(op, 1.0) * (FFN_SCALE_FACTOR if "FFN" in name else 1.0)] )
            
            # L2 模块权重 W_inner
            w_inner_m = N_m_total / total_ops

            # --- L3 Alpha 因子应用 ---
            alpha = depth_weight
            alpha_str = f"D({depth_weight:.3f})"
            
            is_ln = "LayerNorm" in name or "layernorm" in name.lower()
            is_attn_or_ffn = "Attention" in name or "FFN" in name or model_type == "Qwen"
            
            # Attn & FFN 模块应用 LN 和 Residual 权重
            if is_attn_or_ffn:
                alpha = ln_weight * residual_weight * depth_weight
                alpha_str = f"L({ln_weight:.2f})*R({residual_weight:.2f})*D"
                if "FFN" in name:
                    # 注意： FFN scale factor 已经乘在 s_final 中，这里不重复乘
                    pass 
            
            # 最终模块贡献
            contrib = mu_m * alpha
            
            # 累加均值 (线性叠加)
            total_layer_sdc_mean += contrib
            
            # 累加方差 (方差按 (alpha/W_inter) 平方缩放后相加，这里的 W_inter 还没应用)
            total_layer_sdc_variance += sigma_m_sq_raw * (alpha ** 2)

            if is_tracing:
                print(f"{name:<25} | {w_inner_m:<20.8f} | {mu_m:<15.8f} | {alpha_str:<40} | \033[94m{contrib:.8f}\033[0m")

        if is_tracing:
            print("-" * 120)
            print_row("L3.Result", f"Layer {layer_num} SDC Mean (mu_l)", "Sum(Contribs)", total_layer_sdc_mean, is_final=True)
            print_row("L3.Result", f"Layer {layer_num} SDC Var (sigma^2_l)", "Sum(alpha^2 * sigma^2_m_raw)", total_layer_sdc_variance, is_final=False, decimals=12)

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
    if model_type == "Qwen":
        return 1.0
    return 1.0


# === 主预测函数 ===
def predict_model_sdc_with_variance(file_path: str, layer_rates_dict: Dict[int, Tuple], confidence_level: float, current_model_name: str, input_num: int):
    """
    L4 最终聚合追踪：W_inter 聚合
    """
    is_tracing_input = TRACE_CONFIG["enabled"] and input_num == TRACE_CONFIG["target_input"]

    try:
        df = pd.read_excel(file_path)
        # ... (文件读取和清洗保持不变) ...
        essential_cols = ["ModelType", "LayerNum", "Component", "hidden_size", "token", "batch_size"] + OP_COLUMNS
        missing_cols = [col for col in essential_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"操作统计文件 {file_path} 缺失必要列: {missing_cols}")

        model_type_raw = df["ModelType"].iloc[0]
        if pd.isna(model_type_raw):
            raise ValueError("ModelType 列为空")
            
        if "Qwen2.5" in current_model_name:
            model_type = "Qwen"
        elif "T5" in current_model_name:
            model_type = "T5"
        elif model_type_raw.startswith("Bert"):
            model_type = "Bert"
        else:
            model_type = model_type_raw
            
        df['LayerNum'] = df['LayerNum'].fillna(-1).astype(int)
        for col in OP_COLUMNS + ["hidden_size", "token", "batch_size"]:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df["total_ops"] = df[OP_COLUMNS].sum(axis=1)
        df["input_size"] = df["batch_size"] * df["token"] * df["hidden_size"]
        total_input_size = df["input_size"].sum()
        max_layer_num = df['LayerNum'].max()

        total_model_sdc = SDCParams(0.0, 0.0)
        layer_contribs = [] # 用于追踪

        if is_tracing_input:
            print_header("LEVEL 4: FINAL AGGREGATION (INTER-LAYER WEIGHTING)")
            print_row("L4.Info", "Total Input Size (I_total)", "Sum(I_l)", int(total_input_size))

        for layer_num in sorted(df['LayerNum'].unique()):
            if layer_num == -1:
                continue

            layer_df = df[df['LayerNum'] == layer_num].copy()
            layer_ops = layer_df["total_ops"].sum()
            layer_input = layer_df["input_size"].sum()

            if layer_ops == 0:
                continue

            layer_rates = layer_rates_dict.get(layer_num, (0.25, 0.25, 0.25, 0.25))
            
            # 只有目标层才会进行详细的L1-L3追踪
            is_tracing_layer = is_tracing_input and layer_num == TRACE_CONFIG["target_layer"]
            
            # 步骤 1: 计算层的 SDC 参数 (包含方差)
            layer_sdc_params = calculate_layer_sdc(layer_df, layer_num, model_type, layer_rates, is_tracing=is_tracing_layer)
            
            # 步骤 2: 模型的加权 (W_inter)
            input_ratio = layer_input / total_input_size if total_input_size > 0 else 0.0
            
            weighted_layer_params = layer_sdc_params * input_ratio
            total_model_sdc += weighted_layer_params

            if is_tracing_layer:
                print("\n" + "="*80)
                print_row("L4.Layer", f"Layer {layer_num} Input (I_l)", "batch*token*hidden", int(layer_input))
                print_row("L4.Layer", "Inter-Layer Weight (W_inter)", "I_l / I_total", input_ratio)
                print_row("L4.Layer", "Weighted SDC Mean (Pre-Task)", "SDC_l * W_inter", weighted_layer_params.mean, is_final=True)
                print("="*80 + "\n")
                
            layer_contribs.append({
                'Layer': layer_num, 
                'Mean': weighted_layer_params.mean, 
                'W_inter': input_ratio
            })

        # 步骤 3: 任务标量缩放
        tau_task = compute_tau_task(model_type, max_layer_num)
        
        if is_tracing_input:
            print_header("LEVEL 4: TASK ADJUSTMENT")
            print_row("L4.Task", "Total SDC Mean (Pre-Task)", "Sum(SDC_l * W_inter)", total_model_sdc.mean)
            print_row("L4.Task", "Task Scalar (tau_task)", "1 - 1/C (Roberta)", tau_task)

        total_model_sdc = total_model_sdc * tau_task

        if is_tracing_input:
            print_row("L4.Final", "FINAL SDC Mean (mu_model)", "SDC_pre * tau_task", total_model_sdc.mean, is_final=True)
            print_row("L4.Final", "FINAL SDC Var (sigma^2_model)", "Var_pre * tau_task^2", total_model_sdc.variance, is_final=False, decimals=12)


        return total_model_sdc

    except Exception as e:
        if is_tracing_input:
            print(f"预测失败 ({file_path}): {str(e)}")
            traceback.print_exc()
        return None


# === 主程序 ===
if __name__ == "__main__":
    start_time = time.time()
    
    SUPPORTED_MODELS = [
        "PubMedBert", "CodeBert", "Roberta", "T5encoder", 
        "T5decoder", "GPT2", "Bert-Small", "Bert-Medium", "Bert-Base",
        "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B"
    ]
    CONFIDENCE_LEVEL = 0.95

    # 假设这些目录已存在
    INPUT_ATTENTION_BASE_DIR = "./model_attention4/"
    INPUT_OPS_BASE_DIR = "./model_processing/"
    OUTPUT_ESTIMATION_DIR = "./model_estimation4/"

    print("可用模型分析工具:")
    for i, model in enumerate(SUPPORTED_MODELS, 1):
        print(f"{i}. {model}")

    try:
        choice_input = input(f"\n请选择模型编号 (1-{len(SUPPORTED_MODELS)}) 或名称: ").strip()
        
        model_name = ""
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
            
            # 跳过非目标输入的详细追踪
            if TRACE_CONFIG["enabled"] and i != TRACE_CONFIG["target_input"]:
                print(f"处理输入 {i}... (跳过详细追踪)")
            elif TRACE_CONFIG["enabled"]:
                print(f"\n\n====================== DEBUG TRACE START: INPUT {i} ======================")
                print(f"Targeting Layer {TRACE_CONFIG['target_layer']} for detailed output.")
            else:
                print(f"\n处理输入 {i}...")

            try:
                # 步骤 1: 加载 Attention 模式
                layer_rates = load_layer_rates(attention_path)

                if not os.path.exists(ops_path):
                    raise FileNotFoundError(f"操作统计文件不存在: {ops_path}")

                # 步骤 2: 预测 SDC (包含方差) - 传入 input_num 用于控制追踪
                result = predict_model_sdc_with_variance(ops_path, layer_rates, CONFIDENCE_LEVEL, model_name, i)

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
                    print(f"  输入 {i} 完成. SDC Mean: {result.mean:.6f}, Variance: {result.variance:.12f}")
                else:
                    print(f"  输入 {i} 失败。")

            except Exception as e:
                print(f"  输入 {i} 处理失败: {str(e)}")
                if TRACE_CONFIG["enabled"] and i == TRACE_CONFIG["target_input"]:
                    traceback.print_exc()

            if TRACE_CONFIG["enabled"] and i == TRACE_CONFIG["target_input"]:
                print(f"====================== DEBUG TRACE END: INPUT {i} ======================\n")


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