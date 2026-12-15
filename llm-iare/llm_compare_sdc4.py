import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import matplotlib.ticker as mtick
from matplotlib.colors import to_rgb, to_hex

# --- 新增：模型显示名称处理逻辑 ---

# 定义需要添加星号（*）标记的模型
MODELS_WITH_STAR = {
    "Qwen2.5-0.5B",
    "Qwen2.5-1.5B",
    "Qwen2.5-3B",
    "Qwen2.5-7B"
}


def get_model_display_name(model_name, star_marker='*'):
    """
    根据模型名称返回用于 Matplotlib 标题的格式化名称。
    使用 LaTeX/Math text 格式添加上标星号。
    """
    if model_name in MODELS_WITH_STAR:
        # 使用 $...$ 包裹来启用 LaTeX/Math text，使用 ^{} 添加上标
        return f"${model_name}^{{{star_marker}}}$"
    return model_name


# --- 绘图函数 (plot_sdc_comparison_ci) ---

def plot_sdc_comparison_ci(model_name):
    """
    根据指定的模型名称，从 ./model_estimation (使用 95% CI) 和
    ./model_realvalue (使用 Mean±Std) 文件夹读取对应的 SDC 数据文件，
    并使用自定义逻辑绘制 Real 和 Predicted SDC 在 Input_Number 1-10
    上的范围、重叠以及平均值，并将图表保存为文件。
    """
    estimation_data_dir = "./model_estimation4"
    real_data_dir = "./model_realvalue"
    output_dir = "./model_compare4"

    estimation_file_path = os.path.join(estimation_data_dir, f"{model_name}_estimation_sdc.xlsx")
    real_file_path = os.path.join(real_data_dir, f"{model_name}_real_sdc.xlsx")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建了输出目录: {output_dir}")

    estimation_df = None
    real_df = None

    if not os.path.exists(estimation_file_path):
        print(f"错误：预测数据文件未找到：{estimation_file_path}")
        print(f"请确保文件 '{model_name}_estimation_sdc.xlsx' 存在于目录 '{estimation_data_dir}' 中。")
        return
    try:
        estimation_df = pd.read_excel(estimation_file_path)
        pred_mean_col = 'Predicted_SDC_Mean'
        pred_ci_lower_col = 'SDC_95%_CI_Lower'
        pred_ci_upper_col = 'SDC_95%_CI_Upper'
        input_col = 'Input_Number'
        required_pred_cols = [input_col, pred_mean_col, pred_ci_lower_col, pred_ci_upper_col]
        if not all(col in estimation_df.columns for col in required_pred_cols):
            missing_cols = [col for col in required_pred_cols if col not in estimation_df.columns]
            print(f"错误：预测数据文件 {estimation_file_path} 中未找到所需的列：{missing_cols}")
            print(f"可用列：{estimation_df.columns.tolist()}")
            return
        estimation_df = estimation_df[(estimation_df[input_col] >= 1) & (estimation_df[input_col] <= 10)].copy()
        estimation_df = estimation_df.rename(columns={
            pred_mean_col: 'Predicted_Mean',
            pred_ci_lower_col: 'Predicted_Lower',
            pred_ci_upper_col: 'Predicted_Upper'
        })

    except pd.errors.EmptyDataError:
        print(f"错误：预测数据文件 {estimation_file_path} 为空。")
        return
    except Exception as e:
        print(f"处理预测数据文件 {estimation_file_path} 时发生意外错误：{e}")
        return

    if not os.path.exists(real_file_path):
        print(f"错误：实际数据文件未找到：{real_file_path}")
        print(f"请确保文件 '{model_name}_real_sdc.xlsx' 存在于目录 '{real_data_dir}' 中。")
        return
    try:
        real_df = pd.read_excel(real_file_path)
        real_mean_col = 'Real_SDC_Mean'
        real_std_col = 'Real_SDC_Std'
        required_real_cols = [input_col, real_mean_col, real_std_col]
        if not all(col in real_df.columns for col in required_real_cols):
            missing_cols = [col for col in required_real_cols if col not in real_df.columns]
            print(f"错误：实际数据文件 {real_file_path} 中未找到所需的列：{missing_cols}")
            print(f"可用列：{real_df.columns.tolist()}")
            return
        real_df = real_df[(real_df[input_col] >= 1) & (real_df[input_col] <= 10)].copy()
        real_df = real_df.rename(columns={
            real_mean_col: 'Real_Mean',
            real_std_col: 'Real_Std'
        })

    except pd.errors.EmptyDataError:
        print(f"错误：实际数据文件 {real_file_path} 为空。")
        return
    except Exception as e:
        print(f"处理实际数据文件 {real_file_path} 时发生意外错误：{e}")
        return

    merged_df = pd.merge(estimation_df[[input_col, 'Predicted_Mean', 'Predicted_Lower', 'Predicted_Upper']],
                         real_df[[input_col, 'Real_Mean', 'Real_Std']],
                         on=input_col,
                         how='outer')

    merged_df = merged_df.sort_values(by=input_col)

    if merged_df.empty:
        print(f"警告：合并后的数据为空，无法绘制图表。请检查文件内容。")
        return

    input_numbers = merged_df[input_col].values
    predicted_means = merged_df['Predicted_Mean'].values
    predicted_lowers = merged_df['Predicted_Lower'].values
    predicted_uppers = merged_df['Predicted_Upper'].values

    real_means = merged_df['Real_Mean'].values
    real_stds = merged_df['Real_Std'].values

    real_lowers = real_means - real_stds
    real_uppers = real_means + real_stds

    predicted_average = np.nanmean(predicted_means)
    real_average = np.nanmean(real_means)

    fig, ax = plt.subplots(figsize=(14, 7))

    x_positions_inputs = np.arange(len(input_numbers))
    avg_x_position = x_positions_inputs[-1] + 2 if len(x_positions_inputs) > 0 else 2

    all_x_positions = list(x_positions_inputs) + [avg_x_position]
    all_x_labels = [str(int(num)) for num in input_numbers] + ['Average']

    bar_spacing = 0.4
    segment_width = bar_spacing * 0.8
    full_range_line_width = segment_width * 1.0
    full_range_line_style = '-'

    cap_horizontal_extent = segment_width
    cap_vertical_thickness = segment_width * 0.8

    real_color = '#e38aa5'  # 加深后的粉色
    pred_color = '#72a6d4'  # 加深后的蓝色
    median_marker_color = 'white'
    median_marker_edge_color_real = real_color
    median_marker_edge_color_pred = pred_color
    median_marker_size = 10

    for i in range(len(input_numbers)):
        rmin, rmed, rmax = real_lowers[i], real_means[i], real_uppers[i]
        pmin, pmed, pmax = predicted_lowers[i], predicted_means[i], predicted_uppers[i]

        x_real = x_positions_inputs[i] - bar_spacing / 2
        x_pred = x_positions_inputs[i] + bar_spacing / 2

        if not np.isnan(rmed) and not np.isnan(rmax) and not np.isnan(rmin):
            ax.vlines(x_real, rmin, rmax, color=real_color, linewidth=full_range_line_width,
                      linestyle=full_range_line_style, zorder=0)
        if not np.isnan(pmed) and not np.isnan(pmax) and not np.isnan(pmin):
            ax.vlines(x_pred, pmin, pmax, color=pred_color, linewidth=full_range_line_width,
                      linestyle=full_range_line_style, zorder=0)

        if not np.isnan(rmed) and not np.isnan(pmed) and not np.isnan(rmin) and not np.isnan(rmax) and not np.isnan(
                pmin) and not np.isnan(pmax):
            overlap_min = max(rmin, pmin)
            overlap_max = min(rmax, pmax)

            if rmin < overlap_min:
                ax.vlines(x_real, rmin, overlap_min, color=real_color, linewidth=segment_width, zorder=1)
            if overlap_min < overlap_max:
                rect_real_overlap = patches.Rectangle((x_real - segment_width / 2, overlap_min), segment_width,
                                                      overlap_max - overlap_min,
                                                      linewidth=0, edgecolor=real_color, facecolor=real_color,
                                                      alpha=0.8, zorder=1)
                ax.add_patch(rect_real_overlap)
            if rmax > overlap_max:
                ax.vlines(x_real, overlap_max, rmax, color=real_color, linewidth=segment_width, zorder=1)

            if not np.isnan(rmin):
                ax.hlines(rmin, x_real - cap_horizontal_extent / 2, x_real + cap_horizontal_extent / 2,
                          color=real_color, linewidth=cap_vertical_thickness, zorder=1)
            if not np.isnan(rmax):
                ax.hlines(rmax, x_real - cap_horizontal_extent / 2, x_real + cap_horizontal_extent / 2,
                          color=real_color, linewidth=cap_vertical_thickness, zorder=1)

            if not np.isnan(rmed):
                ax.plot(x_real, rmed, marker='o', color=median_marker_color, markersize=median_marker_size,
                        markeredgecolor=median_marker_edge_color_real, zorder=2)

            if pmin < overlap_min:
                ax.vlines(x_pred, pmin, overlap_min, color=pred_color, linewidth=segment_width, zorder=1)
            if overlap_min < overlap_max:
                rect_pred_overlap = patches.Rectangle((x_pred - segment_width / 2, overlap_min), segment_width,
                                                      overlap_max - overlap_min,
                                                      linewidth=0, edgecolor=pred_color, facecolor=pred_color,
                                                      alpha=0.8, zorder=1)
                ax.add_patch(rect_pred_overlap)
            if pmax > overlap_max:
                ax.vlines(x_pred, overlap_max, pmax, color=pred_color, linewidth=segment_width, zorder=1)

            if not np.isnan(pmin):
                ax.hlines(pmin, x_pred - cap_horizontal_extent / 2, x_pred + cap_horizontal_extent / 2,
                          color=pred_color, linewidth=cap_vertical_thickness, zorder=1)
            if not np.isnan(pmax):
                ax.hlines(pmax, x_pred - cap_horizontal_extent / 2, x_pred + cap_horizontal_extent / 2,
                          color=pred_color, linewidth=cap_vertical_thickness, zorder=1)

            if not np.isnan(pmed):
                ax.plot(x_pred, pmed, marker='o', color=median_marker_color, markersize=median_marker_size,
                        markeredgecolor=median_marker_edge_color_pred, zorder=2)

        elif not np.isnan(rmed) and not np.isnan(rmin) and not np.isnan(rmax):
            if not np.isnan(rmin):
                ax.hlines(rmin, x_real - cap_horizontal_extent / 2, x_real + cap_horizontal_extent / 2,
                          color=real_color, linewidth=cap_vertical_thickness, zorder=1)
            if not np.isnan(rmax):
                ax.hlines(rmax, x_real - cap_horizontal_extent / 2, x_real + cap_horizontal_extent / 2,
                          color=real_color, linewidth=cap_vertical_thickness, zorder=1)
            if not np.isnan(rmed):
                ax.plot(x_real, rmed, marker='o', color=median_marker_color, markersize=median_marker_size,
                        markeredgecolor=median_marker_edge_color_real, zorder=2)

        elif not np.isnan(pmed) and not np.isnan(pmin) and not np.isnan(pmax):
            if not np.isnan(pmin):
                ax.hlines(pmin, x_pred - cap_horizontal_extent / 2, x_pred + cap_horizontal_extent / 2,
                          color=pred_color, linewidth=cap_vertical_thickness, zorder=1)
            if not np.isnan(pmax):
                ax.hlines(pmax, x_pred - cap_horizontal_extent / 2, x_pred + cap_horizontal_extent / 2,
                          color=pred_color, linewidth=cap_vertical_thickness, zorder=1)
            if not np.isnan(pmed):
                ax.plot(x_pred, pmed, marker='o', color=median_marker_color, markersize=median_marker_size,
                        markeredgecolor=median_marker_edge_color_pred, zorder=2)

    x_avg_real = avg_x_position - bar_spacing / 2
    x_avg_pred = avg_x_position + bar_spacing / 2

    if not np.isnan(real_average):
        ax.plot(x_avg_real, real_average, marker='X', markersize=10, color=real_color, linestyle='None', zorder=3,
                label='Real Average')
    if not np.isnan(predicted_average):
        ax.plot(x_avg_pred, predicted_average, marker='X', markersize=10, color=pred_color, linestyle='None', zorder=3,
                label='Predicted Average')

    # 修改标题以显示星号
    display_name = get_model_display_name(model_name)
    ax.set_title(f"{display_name} Real vs Predicted SDC Comparison (Predicted using 95% CI)", fontsize=14)

    ax.set_xlabel("Input Number / Average", fontsize=12)
    ax.set_ylabel("SDC rate", fontsize=12)
    ax.set_xticks(all_x_positions)
    ax.set_xticklabels(all_x_labels)

    legend_full_range_real = Line2D([0], [0], color=real_color, linewidth=full_range_line_width,
                                    linestyle=full_range_line_style, label='LLTFI SDC Full Range (Mean±Std)')
    legend_full_range_pred = Line2D([0], [0], color=pred_color, linewidth=full_range_line_width,
                                    linestyle=full_range_line_style, label='Predicted SDC Full Range (95% CI)')
    legend_segmented_range_real = patches.Patch(color=real_color, alpha=0.8, label='LLTFI SDC Segmented Range')
    legend_segmented_range_pred = patches.Patch(color=pred_color, alpha=0.8, label='Predicted SDC Segmented Range')
    legend_median_real = Line2D([0], [0], marker='o', color=median_marker_color, label='LLTFI SDC Median',
                                markeredgecolor=median_marker_edge_color_real, markersize=median_marker_size,
                                linestyle='None')
    legend_median_pred = Line2D([0], [0], marker='o', color=median_marker_color, label='Predicted SDC Median',
                                markeredgecolor=median_marker_edge_color_pred, markersize=median_marker_size,
                                linestyle='None')

    handles, labels = ax.get_legend_handles_labels()

    handles.extend([legend_full_range_real, legend_full_range_pred,
                    legend_segmented_range_real, legend_segmented_range_pred,
                    legend_median_real, legend_median_pred])
    labels.extend([h.get_label() for h in [legend_full_range_real, legend_full_range_pred,
                                           legend_segmented_range_real, legend_segmented_range_pred,
                                           legend_median_real, legend_median_pred]])

    unique_handles = {}
    for h, l in zip(handles, labels):
        if l not in unique_handles:
            unique_handles[l] = h

    handles = list(unique_handles.values())
    labels = list(unique_handles.keys())

    ax.legend(handles=handles, labels=labels, loc='best')

    plt.tight_layout()

    output_filename = os.path.join(output_dir, f"{model_name}_sdc_comparison.png")
    try:
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"图表已保存至：{output_filename}")
    except Exception as e:
        print(f"保存图表时发生错误：{e}")

    plt.close(fig)


# --- 绘图函数 (plot_sdc_line_with_confidence_band) ---

def plot_sdc_line_with_confidence_band(model_name):
    # --- 新增：定义比例因子的敏感性参数 ---
    RATIO_MEAN = 2.5
    RATIO_STD = 1  # 审稿人关心的波动量，可根据 Table 11 实际标准差调整

    # 设置 Times New Roman 字体（IEEE 要求）
    try:
        plt.rcParams['font.family'] = 'Times New Roman'
    except:
        print("警告：系统中未找到 'Times New Roman' 字体，将使用默认字体代替。")

    estimation_data_dir = "./model_estimation4"
    real_data_dir = "./model_realvalue"
    output_dir = "./model_compare4"

    estimation_file_path = os.path.join(estimation_data_dir, f"{model_name}_estimation_sdc.xlsx")
    real_file_path = os.path.join(real_data_dir, f"{model_name}_real_sdc.xlsx")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建了输出目录: {output_dir}")

    if not os.path.exists(estimation_file_path):
        print(f"错误：预测数据文件未找到：{estimation_file_path}")
        return
    try:
        estimation_df = pd.read_excel(estimation_file_path)
        pred_mean_col = 'Predicted_SDC_Mean'
        pred_ci_lower_col = 'SDC_95%_CI_Lower'
        pred_ci_upper_col = 'SDC_95%_CI_Upper'
        input_col = 'Input_Number'
        required_pred_cols = [input_col, pred_mean_col, pred_ci_lower_col, pred_ci_upper_col]
        if not all(col in estimation_df.columns for col in required_pred_cols):
            missing_cols = [col for col in required_pred_cols if col not in estimation_df.columns]
            print(f"错误：预测数据文件缺列：{missing_cols}")
            return
        estimation_df = estimation_df[(estimation_df[input_col] >= 1) & (estimation_df[input_col] <= 10)].copy()
    except Exception as e:
        print(f"处理预测数据文件时错误：{e}")
        return

    if not os.path.exists(real_file_path):
        print(f"错误：实际数据文件未找到：{real_file_path}")
        return
    try:
        real_df = pd.read_excel(real_file_path)
        real_mean_col = 'Real_SDC_Mean'
        real_std_col = 'Real_SDC_Std'
        required_real_cols = [input_col, real_mean_col, real_std_col]
        if not all(col in real_df.columns for col in required_real_cols):
            missing_cols = [col for col in required_real_cols if col not in real_df.columns]
            print(f"错误：实际数据文件缺列：{missing_cols}")
            return
        real_df = real_df[(real_df[input_col] >= 1) & (real_df[input_col] <= 10)].copy()
    except Exception as e:
        print(f"处理实际数据文件时错误：{e}")
        return

    merged_df = pd.merge(estimation_df, real_df, on=input_col, how='outer')
    merged_df = merged_df.sort_values(by=input_col)
    if merged_df.empty:
        print("警告：合并后数据为空。")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    real_color = '#e38aa5'
    pred_color = '#72a6d4'
    sens_color = 'black'  # 或 '#000000'

    # --- 1. 绘制 LLTFI 真实值 ---
    ax.plot(merged_df[input_col], merged_df['Real_SDC_Mean'], color=real_color, label='LLTFI(Mean)', marker='o')
    ax.fill_between(merged_df[input_col],
                    merged_df['Real_SDC_Mean'] - merged_df['Real_SDC_Std'],
                    merged_df['Real_SDC_Mean'] + merged_df['Real_SDC_Std'],
                    color=real_color, alpha=0.2, label='LLTFI SDC (Mean±Std)')

    # --- 2. 绘制 LLM-IARE 预测值与原始 CI 带 ---
    ax.plot(merged_df[input_col], merged_df['Predicted_SDC_Mean'], color=pred_color, label='LLM-IARE(Mean)',
            marker='x')
    ax.fill_between(merged_df[input_col],
                    merged_df['SDC_95%_CI_Lower'],
                    merged_df['SDC_95%_CI_Upper'],
                    color=pred_color, alpha=0.2, label='Predicted SDC (95% CI)')

    # --- 3. 新增：计算并绘制比例因子敏感性包络线 (体现因子变动导致的上下漂移) ---
    # 推算原始 newFI 强度，并计算 Ratio 波动下的 SDC 范围
    newfi_est = merged_df['Predicted_SDC_Mean'] * RATIO_MEAN
    sens_upper = newfi_est / (RATIO_MEAN - RATIO_STD)
    sens_lower = newfi_est / (RATIO_MEAN + RATIO_STD)

    # 使用斜纹 (hatch) 区分系统不确定性包络线
    ax.fill_between(merged_df[input_col], sens_lower, sens_upper,
                    edgecolor=pred_color, facecolor='none', hatch='///', alpha=0.2)

    # --- 4. 优化：绘制右侧垂直敏感条 (Sensitivity Bar) ---
    last_x = merged_df[input_col].iloc[-1]
    last_y = merged_df['Predicted_SDC_Mean'].iloc[-1]

    # 确定位置：在最后一个点右侧一点
    bar_x = last_x + 0.4

    # 绘制垂直主干线
    ax.vlines(bar_x + 0.1, sens_lower.iloc[-1], sens_upper.iloc[-1], color=sens_color, linewidth=2)

    # 绘制上端点箭头 (Ratio 变小时，SDC 变大)
    ax.annotate('', xy=(bar_x + 0.1, sens_upper.iloc[-1]), xytext=(bar_x + 0.1, last_y),
                arrowprops=dict(arrowstyle='->', color=sens_color, lw=2))
    # 绘制下端点箭头 (Ratio 变大时，SDC 变小)
    ax.annotate('', xy=(bar_x + 0.1, sens_lower.iloc[-1]), xytext=(bar_x + 0.1, last_y),
                arrowprops=dict(arrowstyle='->', color=sens_color, lw=2))

    # 添加文本标签：清晰标注 Ratio 的变动方向
    # 在上端标注：Ratio↓ (意味着 SDC↑)
    ax.text(bar_x - 0.35, sens_upper.iloc[-1] + 0.001, r'Ratio$\downarrow$',
            fontsize=22, color=sens_color, va='center', fontweight='bold')
    # 在下端标注：Ratio↑ (意味着 SDC↓)
    ax.text(bar_x - 0.35, sens_lower.iloc[-1] - 0.001, r'Ratio$\uparrow$',
            fontsize=22, color=sens_color, va='center', fontweight='bold')


    # --- 调整坐标轴范围以容纳标注 ---
    ax.set_xlim(merged_df[input_col].min() - 0.5, merged_df[input_col].max() + 1.8)

    # 平均线
    real_avg = np.nanmean(merged_df['Real_SDC_Mean'])
    pred_avg = np.nanmean(merged_df['Predicted_SDC_Mean'])

    if not np.isnan(real_avg):
        ax.axhline(y=real_avg, color=real_color, linestyle='--', alpha=1,
                   label=f'Real Avg: {real_avg:.4f}')
    if not np.isnan(pred_avg):
        ax.axhline(y=pred_avg, color=pred_color, linestyle='--', alpha=1,
                   label=f'Predicted Avg: {pred_avg:.4f}')

    # 设置标签和刻度字体大小
    ax.set_xlabel("Input Number", fontsize=26)
    ax.set_ylabel("SDC rate", fontsize=26)
    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)

    # 稍微拓宽 x 轴以容纳敏感条文字
    ax.set_xlim(merged_df[input_col].min() - 0.5, merged_df[input_col].max() + 1.2)

    # 格式化 y 轴
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.4f'))
    ax.grid(True, linestyle='--', alpha=0.7)

    # 移除标题和图例
    ax.set_title("")
    ax.legend().set_visible(False)

    # 保存图像
    output_filename = os.path.join(output_dir, f"{model_name}_sdc_line_with_confidence_band.pdf")
    try:
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"图表已保存至：{output_filename}")
    except Exception as e:
        print(f"保存图表失败：{e}")

    plt.close(fig)


def plot_common_legend(output_path="common_legend.pdf"):
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches

    try:
        plt.rcParams['font.family'] = 'Times New Roman'
    except:
        print("警告：系统中未找到 'Times New Roman' 字体，将使用默认字体代替。")

    # 稍微拓宽 figure 以容纳新增项
    fig = plt.figure(figsize=(12, 1.8))

    real_color = '#e38aa5'
    pred_color = '#72a6d4'

    handles = [
        mlines.Line2D([], [], color=real_color, marker='o', linestyle='-', label='LLTFI(Mean)'),
        mpatches.Patch(color=real_color, alpha=0.2, label='LLTFI(Mean±Std)'),
        mlines.Line2D([], [], color=pred_color, marker='x', linestyle='-', label='LLM-IARE(Mean)'),
        mpatches.Patch(color=pred_color, alpha=0.2, label='LLM-IARE(95% CI)'),
        # --- 新增：图例中的敏感性包络线标识 ---
        mpatches.Patch(edgecolor=pred_color, facecolor='none', hatch='///', label='Ratio Sensitivity'),
        mlines.Line2D([], [], color='gray', linestyle='--', label='Average SDC rate')
    ]

    legend = fig.legend(
        handles=handles,
        loc='center',
        ncol=3,  # 改为 3 列更平衡
        fontsize=20,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.5,
        handletextpad=0.8
    )

    plt.savefig(output_path, dpi=400, bbox_inches='tight')
    print(f"图例图已保存到：{output_path}")
    plt.close(fig)


def blend_with_white(hex_color, alpha):
    """
    将颜色与白色按 alpha 混合，得到伪透明颜色（防止柱子重合后颜色加深）
    """
    rgb = np.array(to_rgb(hex_color))
    white = np.array([1.0, 1.0, 1.0])
    blended_rgb = alpha * rgb + (1 - alpha) * white
    return to_hex(blended_rgb)


# --- 绘图函数 (plot_accuracy_comparison) ---

def plot_accuracy_comparison(model_name):
    try:
        plt.rcParams['font.family'] = 'Times New Roman'
    except Exception:
        print("警告：未找到 Times New Roman 字体，使用默认字体。")

    estimation_data_dir = "./model_estimation4"
    real_data_dir = "./model_realvalue"
    output_dir = "./model_compare4"

    estimation_file_path = os.path.join(estimation_data_dir, f"{model_name}_estimation_sdc.xlsx")
    real_file_path = os.path.join(real_data_dir, f"{model_name}_real_sdc.xlsx")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if not os.path.exists(estimation_file_path):
        print(f"预测数据文件未找到: {estimation_file_path}")
        return
    if not os.path.exists(real_file_path):
        print(f"真实数据文件未找到: {real_file_path}")
        return

    # 加载数据
    estimation_df = pd.read_excel(estimation_file_path)
    real_df = pd.read_excel(real_file_path)

    pred_mean_col = 'Predicted_SDC_Mean'
    real_mean_col = 'Real_SDC_Mean'
    input_col = 'Input_Number'

    estimation_df = estimation_df[(estimation_df[input_col] >= 1) & (estimation_df[input_col] <= 10)].copy()
    real_df = real_df[(real_df[input_col] >= 1) & (real_df[input_col] <= 10)].copy()
    estimation_df['Predicted_Accuracy_Mean'] = 1 - estimation_df[pred_mean_col]
    real_df['Real_Accuracy_Mean'] = 1 - real_df[real_mean_col]

    merged_df = pd.merge(estimation_df[[input_col, 'Predicted_Accuracy_Mean']],
                         real_df[[input_col, 'Real_Accuracy_Mean']],
                         on=input_col, how='outer').sort_values(by=input_col)

    if merged_df.empty:
        print("数据为空，无法绘图。")
        return

    input_numbers = merged_df[input_col].values
    predicted_accuracy_means = merged_df['Predicted_Accuracy_Mean'].values
    real_accuracy_means = merged_df['Real_Accuracy_Mean'].values
    predicted_accuracy_average = np.nanmean(predicted_accuracy_means)
    real_accuracy_average = np.nanmean(real_accuracy_means)

    fig, ax = plt.subplots(figsize=(14, 8))

    x_positions_inputs = np.arange(len(input_numbers))
    avg_x_position = x_positions_inputs[-1] + 2 if len(x_positions_inputs) > 0 else 2
    all_x_positions = list(x_positions_inputs) + [avg_x_position]
    all_x_labels = [str(int(num)) for num in input_numbers] + ['Average']

    bar_width_real = 0.6
    bar_width_pred = 0.3

    real_color = '#e38aa5'
    pred_color = '#72a6d4'
    real_filled_color = blend_with_white(real_color, 0.2)
    pred_filled_color = blend_with_white(pred_color, 0.2)

    # 真实数据柱状图
    ax.bar(x_positions_inputs, real_accuracy_means, bar_width_real,
           label='Real Accuracy Mean', facecolor=real_filled_color, edgecolor=real_color, zorder=1)

    # 预测数据柱状图
    ax.bar(x_positions_inputs, predicted_accuracy_means, bar_width_pred,
           label='Predicted Accuracy Mean', facecolor=pred_filled_color, edgecolor=pred_color, zorder=2)

    # 平均值柱状图
    if not np.isnan(real_accuracy_average):
        ax.bar(avg_x_position, real_accuracy_average, bar_width_real,
               facecolor=real_filled_color, edgecolor=real_color, zorder=1)
    if not np.isnan(predicted_accuracy_average):
        ax.bar(avg_x_position, predicted_accuracy_average, bar_width_pred,
               facecolor=pred_filled_color, edgecolor=pred_color, zorder=2)

    ax.set_ylim(0.9, 1.01)
    ax.set_yticks(np.arange(0.90, 1.01, 0.02))
    ax.tick_params(axis='y', labelsize=28)
    ax.set_xlabel("Input Number / Average", fontsize=30)
    ax.set_xticks(all_x_positions)
    ax.set_xticklabels(all_x_labels, fontsize=28)
    ax.set_ylabel('Data Integrity Rate', fontsize=30)

    # 标题部分，保持原样（如果不需要标题，则无需修改）
    ax.set_title("")
    ax.legend().set_visible(False)

    # 误差标注
    for i in range(len(input_numbers)):
        real_acc = real_accuracy_means[i]
        pred_acc = predicted_accuracy_means[i]
        x_pos = x_positions_inputs[i]

        if not np.isnan(real_acc) and not np.isnan(pred_acc):
            err = abs((pred_acc - real_acc) / real_acc) * 100 if abs(real_acc) > 1e-9 else abs(
                (pred_acc - real_acc)) * 100
            label_text = f'{err:.2f}%'  # 添加了 \\ 来转义百分号，使其在 LaTeX 格式中正确显示
            max_height = max(real_acc, pred_acc)
            ax.annotate(label_text, xy=(x_pos, max_height), xytext=(0, 3),
                        textcoords="offset points", ha='center', va='bottom', fontsize=22)

    if not np.isnan(real_accuracy_average) and not np.isnan(predicted_accuracy_average):
        err = abs((predicted_accuracy_average - real_accuracy_average) / real_accuracy_average) * 100 if abs(
            real_accuracy_average) > 1e-9 else abs(predicted_accuracy_average - real_accuracy_average) * 100
        avg_label_text = f'{err:.2f}%'  # 添加了 \\ 来转义百分号
        avg_max_height = max(real_accuracy_average, predicted_accuracy_average)
        ax.annotate(avg_label_text, xy=(avg_x_position, avg_max_height), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=24)

    fig.tight_layout()
    output_filename = os.path.join(output_dir, f"{model_name}_accuracy_mean_comparison.pdf")
    try:
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"图表已保存至：{output_filename}")
    except Exception as e:
        print(f"保存图表时出错：{e}")
    finally:
        plt.close(fig)


def plot_common_legend_accuracy(output_path="common_legend_accuracy.pdf"):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import to_rgba

    try:
        plt.rcParams['font.family'] = 'Times New Roman'
    except:
        print("警告：系统中未找到 'Times New Roman' 字体，将使用默认字体代替。")

    # 更紧凑的 figure 尺寸（你可以试试 8 x 1.0 或 7.5 x 0.9）
    fig = plt.figure(figsize=(7.5, 1.0))

    real_color = '#e38aa5'
    pred_color = '#72a6d4'

    handles = [
        mpatches.Patch(facecolor=to_rgba(real_color, alpha=0.2), edgecolor=real_color,
                       label='LLTFI Data Integrity Rate'),
        mpatches.Patch(facecolor=to_rgba(pred_color, alpha=0.2), edgecolor=pred_color,
                       label='LLM-IARE Data Integrity Rate')
    ]

    # 用 fig.legend 替代 ax.legend，使其占据整个 figure 空间
    legend = fig.legend(
        handles=handles,
        loc='center',
        ncol=2,
        fontsize=20,  # 建议减小字体匹配紧凑布局
        frameon=False,
        fancybox=True,
        shadow=True,
        columnspacing=1.2,
        handlelength=2.5,
        handletextpad=0.8
    )

    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_alpha(0.8)

    # 保存时自动裁剪边界
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"准确率图例图已保存到：{output_path}")
    except Exception as e:
        print(f"保存准确率图例图时发生错误：{e}")
    plt.close(fig)


# --- 获取用户输入并调用函数 ---

available_models = [
    "PubMedBert", "CodeBert", "Roberta", "T5encoder", "T5decoder", "GPT2",
    "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B"  # 增加了 Qwen2.5 系列模型
]

print("请选择一个模型进行绘图:")
for i, model in enumerate(available_models):
    # 在选择菜单中显示带星号的模型
    display_model = model + "*" if model in MODELS_WITH_STAR else model
    print(f"{i + 1}. {display_model}")

selected_model = None
while selected_model is None:
    try:
        choice = input(f"请输入模型编号 (1-{len(available_models)}): ")
        if not choice.isdigit():
            print("输入无效，请输入一个数字。")
            continue

        choice = int(choice)
        if 1 <= choice <= len(available_models):
            selected_model = available_models[choice - 1]
        else:
            print("无效的编号，请重新输入。")
    except ValueError:
        print("输入无效，请输入一个有效的数字编号。")
    except Exception as e:
        print(f"发生错误：{e}")
        break

if selected_model:
    print(f"\n您选择了模型: {get_model_display_name(selected_model)}")
    print("请选择要绘制的图表类型:")
    print("1. SDC 比较图 (包含范围，您原先的自定义图)")
    print("2. 准确率 (1-SDC) 平均值柱状图 (中心对齐，显示差异百分比)")
    print("3. SDC 带区域阴影的折线图 (Line Plot with Shaded Area / Confidence Band)")
    print("4. 同时绘制 SDC 比较图和准确率平均值柱状图")
    print("5. 同时绘制 SDC 比较图和 SDC 带区域阴影的折线图")
    print("6. 同时绘制准确率平均值柱状图和 SDC 带区域阴影的折线图")
    print("7. 绘制所有三种图")

    plot_choice = None
    while plot_choice is None:
        try:
            choice = input("请输入图表类型编号 (1-7): ")
            if not choice.isdigit():
                print("输入无效，请输入一个数字。")
                continue

            choice = int(choice)
            if 1 <= choice <= 7:
                plot_choice = choice
            else:
                print("无效的编号，请重新输入。")
        except ValueError:
            print("输入无效，请输入一个有效的数字编号。")
        except Exception as e:
            print(f"发生错误：{e}")
            break

    if plot_choice == 1:
        print(f"\n正在为模型 {selected_model} 绘制 SDC 比较图...")
        plot_sdc_comparison_ci(selected_model)
    elif plot_choice == 2:
        print(f"\n正在为模型 {selected_model} 绘制准确率平均值柱状图...")
        plot_accuracy_comparison(selected_model)
        plot_common_legend_accuracy("model_compare/common_legend_accuracy.pdf")  # 新增准确率图例函数调用
    elif plot_choice == 3:
        print(f"\n正在为模型 {selected_model} 绘制 SDC 带区域阴影的折线图...")
        plot_sdc_line_with_confidence_band(selected_model)
        plot_common_legend("model_compare/common_legend.pdf")
    elif plot_choice == 4:
        print(f"\n正在为模型 {selected_model} 同时绘制 SDC 比较图和准确率平均值柱状图...")
        plot_sdc_comparison_ci(selected_model)
        plot_accuracy_comparison(selected_model)
        plot_common_legend_accuracy("model_compare/common_legend_accuracy.pdf")  # 新增准确率图例函数调用
    elif plot_choice == 5:
        print(f"\n正在为模型 {selected_model} 同时绘制 SDC 比较图和 SDC 带区域阴影的折线图...")
        plot_sdc_comparison_ci(selected_model)
        plot_sdc_line_with_confidence_band(selected_model)
    elif plot_choice == 6:
        print(f"\n正在为模型 {selected_model} 同时绘制准确率平均值柱状图和 SDC 带区域阴影的折线图...")
        plot_accuracy_comparison(selected_model)
        plot_sdc_line_with_confidence_band(selected_model)
        plot_common_legend_accuracy("model_compare/common_legend_accuracy.pdf")  # 新增准确率图例函数调用
    elif plot_choice == 7:
        print(f"\n正在为模型 {selected_model} 绘制所有三种图...")
        plot_sdc_comparison_ci(selected_model)
        plot_accuracy_comparison(selected_model)
        plot_sdc_line_with_confidence_band(selected_model)
        plot_common_legend_accuracy("model_compare/common_legend_accuracy.pdf")  # 新增准确率图例函数调用
    else:
        print("无效的图表类型选择。")