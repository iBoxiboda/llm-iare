import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches


# -------------------- 修改后的 CS 折线图绘制函数 --------------------

def plot_cs_line_with_std_band(model_name):
    """
    根据指定的模型名称，从 ./model_estimation 和 ./model_realvalue 文件夹
    读取对应的 CS 数据文件，绘制 Real CS (Mean±Std Band) 和 Predicted CS (Mean Line)
    在 Input_Number 1-10 上的对比折线图。
    """
    # 设置 Times New Roman 字体（IEEE 要求）
    try:
        plt.rcParams['font.family'] = 'Times New Roman'
    except:
        print("警告：系统中未找到 'Times New Roman' 字体，将使用默认字体代替。")

    estimation_data_dir = "./model_estimation4"
    real_data_dir = "./model_realvalue"
    output_dir = "./model_compare4"

    estimation_file_path = os.path.join(estimation_data_dir, f"{model_name}_estimation_cs.xlsx")
    real_file_path = os.path.join(real_data_dir, f"{model_name}_real_cs.xlsx")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建了输出目录: {output_dir}")

    input_col = 'Input_Number'
    pred_mean_col = 'Predicted_CS_Mean'
    real_mean_col = 'Real_CS_Mean'
    real_std_col = 'Real_CS_Std'

    estimation_df = None
    real_df = None

    # --- 1. 加载预测数据 (Estimation Data) ---
    if not os.path.exists(estimation_file_path):
        print(f"错误：预测数据文件未找到：{estimation_file_path}")
        return
    try:
        estimation_df = pd.read_excel(estimation_file_path)
        required_pred_cols = [input_col, pred_mean_col]
        if not all(col in estimation_df.columns for col in required_pred_cols):
            missing_cols = [col for col in required_pred_cols if col not in estimation_df.columns]
            print(f"错误：预测数据文件 {estimation_file_path} 中未找到所需的列：{missing_cols}")
            return
        estimation_df = estimation_df[(estimation_df[input_col] >= 1) & (estimation_df[input_col] <= 10)].copy()

    except Exception as e:
        print(f"处理预测数据文件 {estimation_file_path} 时发生错误：{e}")
        return

    # --- 2. 加载实际数据 (Real Data) ---
    if not os.path.exists(real_file_path):
        print(f"错误：实际数据文件未找到：{real_file_path}")
        return
    try:
        real_df = pd.read_excel(real_file_path)
        required_real_cols = [input_col, real_mean_col]
        if not all(col in real_df.columns for col in required_real_cols):
            missing_cols = [col for col in required_real_cols if col not in real_df.columns]
            print(f"错误：实际数据文件 {real_file_path} 中未找到所需的列：{missing_cols}")
            return

        # 标准差处理：如果不存在，则使用均值的 5%
        if real_std_col not in real_df.columns:
            print(
                f"警告：实际数据文件 {real_file_path} 中未找到列 '{real_std_col}'。将使用 '{real_mean_col}' 均值的5%作为标准差。")
            real_df[real_std_col] = real_df[real_mean_col] * 0.05

        real_df = real_df[(real_df[input_col] >= 1) & (real_df[input_col] <= 10)].copy()

    except Exception as e:
        print(f"处理实际数据文件 {real_file_path} 时发生错误：{e}")
        return

    # --- 3. 数据合并与准备 ---
    merged_df = pd.merge(estimation_df[[input_col, pred_mean_col]],
                         real_df[[input_col, real_mean_col, real_std_col]],
                         on=input_col,
                         how='outer')

    merged_df = merged_df.sort_values(by=input_col).reset_index(drop=True)

    if merged_df.empty:
        print(f"警告：合并后的数据为空，无法绘制图表。请检查文件内容。")
        return

    # 计算标准差边界
    merged_df['Real_CS_Lower'] = merged_df[real_mean_col] - merged_df[real_std_col]
    merged_df['Real_CS_Upper'] = merged_df[real_mean_col] + merged_df[real_std_col]
    merged_df['Real_CS_Lower'] = merged_df['Real_CS_Lower'].clip(lower=0)  # 确保下限不小于 0

    # 计算平均值
    real_avg = np.nanmean(merged_df[real_mean_col])
    pred_avg = np.nanmean(merged_df[pred_mean_col])

    # --- 4. 绘图 ---
    fig, ax = plt.subplots(figsize=(12, 6))

    # ax.set_ylim(ymin=0.6)

    real_color = '#e38aa5'  # LLTFI 粉色
    pred_color = '#72a6d4'  # LLM-IARE 蓝色

    # 绘制 Real CS Mean 及其 Std Band
    ax.plot(merged_df[input_col], merged_df[real_mean_col],
            color=real_color, label='LLTFI CS Mean', marker='o', linewidth=2, markersize=8)

    ax.fill_between(merged_df[input_col],
                    merged_df['Real_CS_Lower'],
                    merged_df['Real_CS_Upper'],
                    color=real_color, alpha=0.2, label='LLTFI CS Std Range')

    # 绘制 Predicted CS Mean Line
    ax.plot(merged_df[input_col], merged_df[pred_mean_col],
            color=pred_color, label='LLM-IARE CS Mean', marker='s', linewidth=2, markersize=8)

    # 绘制平均线
    if not np.isnan(real_avg):
        ax.axhline(y=real_avg, color=real_color, linestyle='--', alpha=1,
                   label=f'LLTFI Avg CS: {real_avg:.3f}')
    if not np.isnan(pred_avg):
        ax.axhline(y=pred_avg, color=pred_color, linestyle='--', alpha=1,
                   label=f'LLM-IARE Avg CS: {pred_avg:.3f}')

    # --- 5. 格式化图表 ---
    ax.set_xlabel("Input Number", fontsize=26)
    ax.set_ylabel("Cosine Similarity", fontsize=26)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)

    # 设置 x 轴刻度为整数
    ax.set_xticks(merged_df[input_col].astype(int).values)
    ax.set_xticklabels(merged_df[input_col].astype(int).values)

    # 格式化 y 轴 (假设 CS 值是小于 1 的概率或分数)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.4f'))
    ax.grid(True, linestyle='--', alpha=1)

    # 移除标题
    ax.set_title("")

    # 创建独立的图例句柄 (用于生成单独图例)
    handles, labels = ax.get_legend_handles_labels()

    # 获取用于独立图例的属性
    legend_handles_properties = [
        {'type': 'line', 'color': real_color, 'linestyle': '-', 'linewidth': 2, 'marker': 'o', 'markersize': 8,
         'label': 'LLTFI CS Mean'},
        {'type': 'fill', 'facecolor': real_color, 'alpha': 0.2, 'label': 'LLTFI CS Std Range'},
        {'type': 'line', 'color': pred_color, 'linestyle': '-', 'linewidth': 2, 'marker': 's', 'markersize': 8,
         'label': 'LLM-IARE CS Mean'},
        {'type': 'line', 'color': real_color, 'linestyle': '--', 'linewidth': 1.5, 'marker': 'None', 'markersize': 0,
         'label': 'LLTFI Average CS'},
        {'type': 'line', 'color': pred_color, 'linestyle': '--', 'linewidth': 1.5, 'marker': 'None', 'markersize': 0,
         'label': 'LLM-IARE Average CS'},
    ]
    legend_labels = [p['label'] for p in legend_handles_properties]

    # 隐藏图表自带图例
    ax.legend().set_visible(False)

    plt.tight_layout()

    # --- 6. 保存图表 ---
    output_filename = os.path.join(output_dir, f"{model_name}_cs_line_with_std_band.pdf")
    try:
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"图表已保存至：{output_filename}")
    except Exception as e:
        print(f"保存图表失败：{e}")

    plt.close(fig)
    return legend_handles_properties, legend_labels


# -------------------- 独立的图例生成函数 (为折线图定制) --------------------

def create_common_line_legend(handles_properties, labels, output_dir):
    try:
        plt.rcParams['font.family'] = 'Times New Roman'
    except:
        print("警告：系统中未找到 'Times New Roman' 字体，将使用默认字体代替。")

    # 调整 figure size，使其适合多行图例
    fig_legend = plt.figure(figsize=(10, 1.2))  # 稍高

    ax_legend = fig_legend.add_subplot(111)

    new_handles = []
    for prop in handles_properties:
        if prop['type'] == 'line':
            # 创建 Line2D 句柄，并处理平均线的特殊标记 ('None')
            new_handles.append(Line2D([0], [0],
                                      color=prop['color'],
                                      linestyle=prop['linestyle'],
                                      linewidth=prop['linewidth'],
                                      marker=prop['marker'],
                                      markersize=prop['markersize']))
        elif prop['type'] == 'fill':
            # 使用 mpatches.Patch 创建填充区域句柄
            new_handles.append(mpatches.Patch(facecolor=prop['facecolor'], alpha=prop['alpha'], edgecolor='none'))

    # 使用 ncol=3 将图例分为 3 列
    ax_legend.legend(new_handles, labels, loc='center', ncol=3, fontsize=18, frameon=False, columnspacing=1.5,
                     handletextpad=0.5)
    ax_legend.set_axis_off()

    legend_output_filename = os.path.join(output_dir, "common_cs_line_legend.pdf")
    try:
        plt.savefig(legend_output_filename, dpi=300, bbox_inches='tight')
        print(f"独立图例已保存至：{legend_output_filename}")
    except Exception as e:
        print(f"保存独立图例时发生错误：{e}")
    plt.close(fig_legend)


# -------------------- 主执行逻辑 (使用新的 CS 折线图函数) --------------------

# 注意：下面的 main 逻辑使用了您原始代码中的结构，但调用的是新的 CS 折线图函数。
available_models = ["PubMedBert", "T5encoder", "T5decoder", "GPT2"]

print("请选择一个模型进行绘图或选择 'all' 绘制所有模型并生成统一图例:")
for i, model in enumerate(available_models):
    print(f"{i + 1}. {model}")
print(f"{len(available_models) + 1}. all")

selected_option = None
while selected_option is None:
    try:
        choice = input(f"请输入选项编号 (1-{len(available_models) + 1}): ")
        if not choice.isdigit():
            print("输入无效，请输入一个数字。")
            continue

        choice = int(choice)
        if 1 <= choice <= len(available_models):
            selected_option = available_models[choice - 1]
        elif choice == len(available_models) + 1:
            selected_option = "all"
        else:
            print("无效的编号，请重新输入。")
    except ValueError:
        print("输入无效，请输入一个有效的数字编号。")
    except Exception as e:
        print(f"发生错误：{e}")
        break

if selected_option:
    common_handles_properties = None
    common_labels = None
    output_dir = "./model_compare4"  # 定义 output_dir

    if selected_option == "all":
        print("\n您选择了绘制所有模型并生成统一图例。")
        for model in available_models:
            # 调用新的 CS 折线图函数
            handles_properties, labels = plot_cs_line_with_std_band(model)
            if handles_properties and labels and common_handles_properties is None:
                common_handles_properties = handles_properties
                common_labels = labels

        # 统一图例生成逻辑 (调用新的图例函数)
        if common_handles_properties and common_labels:
            create_common_line_legend(common_handles_properties, common_labels, output_dir)
        else:
            print("未能生成通用图例，因为没有成功绘制任何图表或获取图例信息。")
    else:
        print(f"\n您选择了模型: {selected_option}")
        print(f"正在为模型 {selected_option} 绘制 CS 平均值折线图 (带标准差带)...")
        # 调用新的 CS 折线图函数
        plot_cs_line_with_std_band(selected_option)
        # 如果只绘制一个，可以选择是否生成图例
        print("如果需要独立图例，请重新选择 'all' 选项。")
else:
    print("未选择模型，程序退出。")