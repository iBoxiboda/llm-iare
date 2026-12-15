# compare_and_filter.py (完整版，包含对 rtd 参数的修改)
import pandas as pd
import numpy as np
import os
import argparse
import sys
import traceback

REAL_VALUE_DIR = "./model_realvalue/"
ALL_MODELS = [
    "PubMedBert", "CodeBert", "Roberta", "T5encoder", 
    "T5decoder", "GPT2"
]

def load_real_sdc_values(model_name):
    """
    从预设路径加载模型的真实 SDC 均值。
    """
    try:
        # 注意: 这里的路径和文件名取决于您的实际设置
        real_file = os.path.join(REAL_VALUE_DIR, f"{model_name}_real_sdc.xlsx")
        
        if not os.path.exists(real_file):
             # print(f"真实值文件未找到: {real_file}")
             return np.nan

        df_real = pd.read_excel(real_file)
        
        # 尝试使用特定列名或第一列
        if 'Real_SDC_Mean' in df_real.columns:
            # 确保求均值时忽略 NaN
            return df_real['Real_SDC_Mean'].mean()
        elif df_real.shape[1] > 0:
            # 假设第一列是 SDC 值
            return df_real.iloc[:, 0].mean()
            
        return np.nan
    except Exception as e:
        # print(f"加载真实 SDC 值失败 for {model_name}: {e}")
        return np.nan

def calculate_alre(predicted_mean, real_mean):
    """
    计算绝对对数相对误差 (Absolute Log Relative Error, ALRE)。
    """
    if real_mean <= 0 or predicted_mean <= 0:
        return np.nan
    return np.abs(np.log(predicted_mean / real_mean))


def main():
    parser = argparse.ArgumentParser(description="计算 SDC 预测结果的平均对数相对误差 (ALRE)。")
    parser.add_argument("--param_tag", required=True, help="参数标签 (例如: r0p60_ld0p70_lt0p70_ffn1p20_df0p015_rtd0p80)")
    parser.add_argument("--output_dir", default="./model_estimation4test/", help="预测结果文件所在的目录")
    parser.add_argument("--log_file", default="./optimization_log_ALRE_arch_rtd.csv", help="优化结果日志文件")
    args = parser.parse_args()

    param_tag = args.param_tag
    
    # 🌟 核心修改: 增加 rtd 参数解析
    params = {}
    
    # 预期标签格式: rX.XX_ldX.XX_ltX.XX_ffnX.XX_dfX.XXX_rtdX.XX
    param_map = {
        "r": "residual", 
        "ld": "layernorm_default", 
        "lt": "layernorm_t5",
        "ffn": "ffn_scale", 
        "df": "depth_factor",
        "rtd": "rtd_effect" # 🌟 新增 RTD 效应
    }
    
    parts = param_tag.split('_')
    
    # 🌟 优化解析逻辑：按缩写长度降序尝试匹配，防止 'r' 错误匹配 'rtd' 或 'ffn'
    sorted_abbrs = sorted(param_map.items(), key=lambda item: len(item[0]), reverse=True)
    
    for part in parts:
        for abbr, full_name in sorted_abbrs:
            if part.startswith(abbr):
                # 提取数值并转换
                value_str = part[len(abbr):].replace('p', '.').replace('n', '-')
                
                try:
                    params[full_name] = float(value_str)
                    break # 成功匹配并转换，跳出内层循环
                except ValueError as e:
                    # 如果转换失败，打印错误并退出，以便排查标签生成问题
                    # print(f"FATAL ERROR: Could not convert value '{value_str}' from part '{part}' (abbr: {abbr}) to float.")
                    # traceback.print_exc(file=sys.stderr)
                    sys.exit(1) # 遇到解析错误，终止脚本
    
    
    # --- ALRE 计算逻辑 ---
    total_alre = 0.0
    valid_comparison_count = 0
    
    for model_name in ALL_MODELS:
        predicted_file = os.path.join(args.output_dir, f"{model_name}_estimation_sdc_{param_tag}.xlsx")
        
        if not os.path.exists(predicted_file): 
            # print(f"预测文件未找到: {predicted_file}")
            continue
            
        try:
            df_pred = pd.read_excel(predicted_file)
            # 确保 'Predicted_SDC_Mean' 存在且不为空
            if 'Predicted_SDC_Mean' not in df_pred.columns or df_pred['Predicted_SDC_Mean'].empty:
                 # print(f"文件 {predicted_file} 缺少 'Predicted_SDC_Mean' 列或数据为空。")
                 continue
                 
            pred_means = df_pred['Predicted_SDC_Mean'].values
            real_mean_sdc = load_real_sdc_values(model_name)
            
            if np.isnan(real_mean_sdc) or real_mean_sdc <= 0: continue

            for pred_mean in pred_means:
                alre = calculate_alre(pred_mean, real_mean_sdc)
                if not np.isnan(alre):
                    total_alre += alre
                    valid_comparison_count += 1
                
        except Exception as e:
            # print(f"处理 {model_name} 的数据时发生错误: {e}")
            continue

    if valid_comparison_count > 0:
        avg_alre = total_alre / valid_comparison_count
    else:
        avg_alre = np.nan
        
    # --- 记录结果到日志文件 ---
    log_exists = os.path.exists(args.log_file)
    with open(args.log_file, 'a') as f:
        # 🌟 更新 CSV 头部，新增 rtd_effect
        if not log_exists:
            header = [
                "ALRE", "Valid_Samples", "param_tag", 
                "residual", "layernorm_default", "layernorm_t5", 
                "ffn_scale", "depth_factor", "rtd_effect"
            ]
            f.write(",".join(header) + "\n")
        
        # 🌟 更新写入行，新增 rtd_effect
        row = [
            f"{avg_alre:.6f}", str(valid_comparison_count), param_tag,
            f"{params.get('residual', np.nan):.4f}", f"{params.get('layernorm_default', np.nan):.4f}",
            f"{params.get('layernorm_t5', np.nan):.4f}", f"{params.get('ffn_scale', np.nan):.4f}",
            f"{params.get('depth_factor', np.nan):.4f}",
            f"{params.get('rtd_effect', np.nan):.4f}" # 🌟 写入 rtd_effect
        ]
        f.write(",".join(row) + "\n")

    if not np.isnan(avg_alre):
        sys.exit(0)
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()