import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from scipy.stats import entropy
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import time

# ==================== 模型选择配置 ====================

model_choices = {
    "1": "aajrami/bert-sr-base",
    "2": "aajrami/bert-sr-medium",
    "3": "aajrami/bert-sr-small",
    "4": "aajrami/bert-mlm-base",
    "5": "aajrami/bert-mlm-medium",
    "6": "aajrami/bert-mlm-small",
    "7": "aajrami/bert-fc-base",
    "8": "aajrami/bert-fc-medium",
    "9": "aajrami/bert-fc-small",
    "10": "aajrami/bert-ascii-base",
    "11": "aajrami/bert-ascii-medium",
    "12": "aajrami/bert-ascii-small",
    "13": "aajrami/bert-rand-base",
    "14": "aajrami/bert-rand-medium",
    "15": "aajrami/bert-rand-small",
}

model_short_names = {
    "aajrami/bert-sr-base": "Bert_base_sr",
    "aajrami/bert-sr-medium": "Bert_medium_sr",
    "aajrami/bert-sr-small": "Bert_small_sr",
    "aajrami/bert-mlm-base": "Bert_base_mlm",
    "aajrami/bert-mlm-medium": "Bert_medium_mlm",
    "aajrami/bert-mlm-small": "Bert_small_mlm",
    "aajrami/bert-fc-base": "Bert_base_fc",
    "aajrami/bert-fc-medium": "Bert_medium_fc",
    "aajrami/bert-fc-small": "Bert_small_fc",
    "aajrami/bert-ascii-base": "Bert_base_ascii",
    "aajrami/bert-ascii-medium": "Bert_medium_ascii",
    "aajrami/bert-ascii-small": "Bert_small_ascii",
    "aajrami/bert-rand-base": "Bert_base_rand",
    "aajrami/bert-rand-medium": "Bert_medium_rand",
    "aajrami/bert-rand-small": "Bert_small_rand",
}

# ==================== 第一部分：注意力分析 ====================
def run_attention_analysis(model_name_str: str, model_short_name: str, input_text: str, output_dir: str, input_number: int):
    """
    加载指定模型，进行注意力分析并保存原始数据。
    统一使用 AutoModel 处理 BERT 变体模型。
    """
    print(f"\n▶️ 开始对模型 '{model_short_name}' (输入 {input_number}) 进行注意力分析...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_str)
        # output_attentions=True 和 output_hidden_states=True 是为了获取注意力权重和隐藏状态
        model = AutoModel.from_pretrained(model_name_str, output_attentions=True, output_hidden_states=True)

        model.to(device)
        model.eval() # 设置模型为评估模式
        print("✅ 模型和 Tokenizer 加载成功。")

    except Exception as e:
        print(f"❌ 加载模型或 Tokenizer 失败: {e}")
        print("请检查模型名称是否正确，或模型是否支持注意力输出。")
        return None

    # 检查 tokenizer 是否有 pad_token，如果没有则尝试使用 eos_token
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"ℹ️ Model '{model_short_name}' tokenizer had no pad_token, setting pad_token to eos_token.")
    elif tokenizer.pad_token is None and tokenizer.eos_token is None:
        print(f"⚠️ Model '{model_short_name}' tokenizer has neither pad_token nor eos_token. Padding might be an issue.")


    # 对输入文本进行编码
    # add_special_tokens=True 添加 [CLS] 和 [SEP] 等特殊 token
    # truncation=True 截断过长的序列
    # padding=True 填充过短的序列到最大长度
    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=True, truncation=True, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 获取用于映射的 token 列表
    tokens_for_mapping_ids = inputs["input_ids"][0].tolist()
    tokens_for_mapping = tokenizer.convert_ids_to_tokens(tokens_for_mapping_ids)
    print(f"用于分析的序列长度 ({model_short_name}, 输入 {input_number}): {len(tokens_for_mapping)} tokens")

    attentions = None
    attention_type_analyzed = "self_attentions" # 默认分析 self-attentions

    with torch.no_grad(): # 在推理时禁用梯度计算
        try:
            outputs = model(**inputs)
            # 尝试从模型输出中获取注意力数据
            attentions = getattr(outputs, 'attentions', None)

            # 如果没有找到 attentions，尝试查找 encoder_attentions (适用于编码器-解码器模型)
            if attentions is None:
                attentions = getattr(outputs, 'encoder_attentions', None)
                if attentions is not None:
                    attention_type_analyzed = "encoder_attentions"

            # 如果仍然没有找到注意力数据
            if attentions is None:
                print(f"❌ 未能在模型输出中找到注意力数据. 请确认模型 '{model_short_name}' 是否支持 output_attentions=True 或其输出结构与预期不符。")
                return None
            else:
                print(f"ℹ️ 提取到 {attention_type_analyzed} 进行分析。")

        except Exception as e:
            print(f"❌ 模型前向传播失败: {e}")
            print("可能是模型结构与预期的注意力输出格式不符。")
            return None

    records = []
    # 检查注意力数据是否有效
    if not attentions or len(attentions) == 0 or attentions[0] is None or len(attentions[0].shape) < 3:
        print("❌ 注意力数据格式异常，无法处理。")
        return None

    # 获取序列长度
    seq_len = attentions[0][0].shape[1]

    # 检查注意力序列长度和 token 映射序列长度是否一致
    if seq_len != len(tokens_for_mapping):
        print(f"❌ 注意力序列长度 ({seq_len}) 与 token 映射序列长度 ({len(tokens_for_mapping)}) 不匹配。数据不一致！")
        print(" 这可能是由于 tokenizer 或模型输出结构异常。")
        return None

    # 遍历每一层、每一个注意力头、每一个 token
    for layer_idx in tqdm(range(len(attentions)), desc=f"处理注意力层 (输入 {input_number})"):
        attn_layer = attentions[layer_idx]
        # 检查当前层的注意力数据形状是否正确 (batch_size, num_heads, seq_len, seq_len)
        if len(attn_layer.shape) != 4:
            print(f"\n⚠️ Layer {layer_idx} 注意力数据形状异常: {attn_layer.shape}. 跳过.")
            continue

        # 提取第一个 batch 的注意力数据 (假设 batch_size 为 1)
        attn_data = attn_layer[0].detach().cpu().numpy()
        num_heads = attn_data.shape[0]

        for head in range(num_heads):
            for token_idx in range(seq_len):
                # 获取当前 token (作为 query) 对所有 token 的注意力权重分布
                attn_row = attn_data[head, token_idx, :]

                # 计算注意力权重的统计量
                row_sum = np.sum(attn_row)
                # 计算熵，用于衡量注意力分布的集中程度。加 1e-9 是为了避免 log(0)。
                attn_entropy = entropy(attn_row + 1e-9, base=2) if row_sum > 1e-9 else 0
                # 计算最大注意力权重
                attn_max = np.max(attn_row) if row_sum > 1e-9 else 0
                # 计算标准差
                attn_std = np.std(attn_row) if row_sum > 1e-9 else 0

                # 将结果记录下来
                records.append({
                    "layer": layer_idx,
                    "head": head,
                    "token_index": token_idx,
                    "attention_entropy": attn_entropy,
                    "attention_max": attn_max,
                    "attention_std": attn_std
                })

    # 将记录转换为 DataFrame
    df = pd.DataFrame(records)

    # 添加 token 字符串列
    df["token"] = df["token_index"].apply(lambda x: tokens_for_mapping[x] if x < len(tokens_for_mapping) else "[INVALID_TOKEN_INDEX]")
    print("ℹ️ 'token' column maps to input tokens.")

    # 保存原始注意力分析数据到 CSV 文件
    output_csv_path = os.path.join(output_dir, f"{model_short_name}_input_{input_number}_attention_analysis.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"✅ 注意力分析完成 (输入 {input_number})，结果保存为 {output_csv_path}")
    return output_csv_path

# ==================== 第二部分：注意力分类 (使用 K-Means) ====================
# Adjusted to directly use n_clusters without special mapping logic for k=3
def classify_attention_patterns_kmeans(analysis_csv_path: str, n_clusters: int):
    """
    读取注意力分析数据，使用 K-Means 对注意力模式进行聚类。
    """
    if not os.path.exists(analysis_csv_path):
        print(f"❌ 注意力分析文件 '{analysis_csv_path}' 不存在。跳过聚类。")
        return None

    print(f"\n▶️ 开始对文件 '{analysis_csv_path}' 进行注意力模式 K-Means 聚类 ({n_clusters} 簇)...")
    df = pd.read_csv(analysis_csv_path)

    features = ['attention_entropy', 'attention_max']
    df_clustering = df[features].copy()
    df_clustering.dropna(subset=features, inplace=True)
    indices_used = df_clustering.index

    if df_clustering.empty:
        print("❌ 用于聚类的数据为空或包含无效值，无法进行 K-Means 聚类。")
        return None

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df_clustering)

    try:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_features)
        print(f"✅ K-Means 聚类完成 ({n_clusters} 簇)。")
    except Exception as e:
        print(f"❌ K-Means 聚类失败: {e}")
        return None

    df["attention_pattern"] = "unclustered"
    df.loc[indices_used, "attention_pattern"] = cluster_labels.astype(str) # Store cluster IDs as strings

    # Save tagged DataFrame to CSV file
    tagged_csv_path = analysis_csv_path.replace("_attention_analysis.csv", f"_attention_kmeans_{n_clusters}_tagged.csv")
    df.to_csv(tagged_csv_path, index=False)

    # Plot clustering results scatter plot
    plt.figure(figsize=(10, 8))
    df_plot = df.dropna(subset=features).copy()
    if "attention_pattern" in df_plot.columns:
        sns.scatterplot(data=df_plot, x="attention_entropy", y="attention_max", hue="attention_pattern", palette="viridis", alpha=0.6, s=20)
    else:
        print("❌ 'attention_pattern' column does not exist after clustering, cannot plot.")
        print(f"✅ Attention K-Means clustering completed, results saved to {tagged_csv_path}")
        return tagged_csv_path

    filename = os.path.basename(analysis_csv_path)
    parts = filename.split("_attention_analysis")[0].split("_input_")
    model_short_name = parts[0]
    input_number_str = parts[1] if len(parts) > 1 else "N/A"

    plt.title(f"Attention Pattern Analysis (K-Means)\nModel: {model_short_name}, Input: {input_number_str}, Clusters: {n_clusters}")
    plt.xlabel("Attention Entropy (bits)")
    plt.ylabel("Max Attention Weight")
    plt.grid(True)
    plt.legend(title="Cluster ID")
    plt.tight_layout()

    plot_png_path = analysis_csv_path.replace("_attention_analysis.csv", f"_attention_kmeans_{n_clusters}_plot.png")
    plt.savefig(plot_png_path)
    plt.close()

    print(f"✅ Attention K-Means clustering completed, results saved to {tagged_csv_path} and {plot_png_path}")
    return tagged_csv_path


# ==================== 第三部分：统计与输出 ====================
def generate_statistics_mapped_patterns(tagged_csv_path: str):
    """
    读取聚类后的注意力数据，生成统计报告并保存到 Excel 文件。
    此函数现在将直接使用 K-Means 簇 ID 作为模式名称。
    """
    if not os.path.exists(tagged_csv_path):
        print(f"❌ 聚类后的注意力文件 '{tagged_csv_path}' 不存在。跳过统计。")
        return

    print(f"\n▶️ 开始生成统计报告 (文件: {tagged_csv_path})...")
    df = pd.read_csv(tagged_csv_path)

    classification_col = "attention_pattern"

    if 'layer' in df.columns:
        df["layer"] = df["layer"] + 1
    else:
        print("❌ DataFrame 中未找到 'layer' 列。无法调整层号和进行分层统计。")
        if classification_col in df.columns:
            total_counts = df[classification_col].value_counts().sort_index()
            total_ratios = (total_counts / total_counts.sum() * 100).round(2)
            total_summary = pd.DataFrame({
                "Total Count": total_counts,
                "Total Ratio (%)": total_ratios
            })
            excel_output_path = tagged_csv_path.replace("_tagged.csv", "_overall.xlsx")

            with pd.ExcelWriter(excel_output_path) as writer:
                total_summary.to_excel(writer, sheet_name="Overall Patterns")
            print(f"✅ 总体统计完成，结果保存到 {excel_output_path}")
        else:
            print("❌ DataFrame 中未找到聚类结果列。无法进行统计。")
        return

    if classification_col in df.columns:
        all_possible_patterns = sorted(df[classification_col].unique())

        layer_pattern_counts = df.groupby(["layer", classification_col]).size().unstack(fill_value=0)

        for pattern in all_possible_patterns:
            if pattern not in layer_pattern_counts.columns:
                layer_pattern_counts[pattern] = 0

        layer_pattern_counts = layer_pattern_counts[all_possible_patterns]

        layer_totals = layer_pattern_counts.sum(axis=1)
        layer_pattern_ratios = layer_pattern_counts.div(layer_totals.replace(0, np.nan), axis=0) * 100
        layer_pattern_ratios = layer_pattern_ratios.round(2).fillna(0)

        summary_cols = []
        for base_col in all_possible_patterns:
            summary_cols.append(base_col)
            summary_cols.append(f"{base_col}_rate")

        summary = pd.concat([layer_pattern_counts[all_possible_patterns], layer_pattern_ratios[all_possible_patterns].rename(columns=lambda x: f"{x}_rate")], axis=1)
        summary = summary[summary_cols]

        total_counts = df[classification_col].value_counts().reindex(all_possible_patterns, fill_value=0)
        total_ratios = (total_counts / total_counts.sum() * 100).round(2)
        total_summary = pd.DataFrame({
            "Total Count": total_counts,
            "Total Ratio (%)": total_ratios
        })

        excel_output_path = tagged_csv_path.replace("_tagged.csv", "_per_layer.xlsx")

        with pd.ExcelWriter(excel_output_path) as writer:
            summary.to_excel(writer, sheet_name="Per Layer Patterns")
            total_summary.to_excel(writer, sheet_name="Overall Patterns")

        print(f"✅ 统计完成（层编号已调整为1-based），结果保存到 {excel_output_path}")
    else:
        print(f"❌ DataFrame 中未找到 '{classification_col}' 列。无法进行统计。")

# ==================== 主程序 ====================
if __name__ == "__main__":
    start_time = time.time()
    print("欢迎使用 Transformer 模型注意力分析工具 (K-Means 聚类版本)！")

    # --- Changes start here ---
    # No longer ask for user input for model choice; iterate through all models
    models_to_analyze = model_choices.items()
    N_CLUSTERS = 4 # Changed k from 3 to 4

    # --- Modified Input File Path ---
    input_file_path = "./model_inputs/Bert_input.txt" # Fixed path in the current directory
    # --------------------------------

    if not os.path.exists(input_file_path):
        print(f"❌ 输入文件 '{input_file_path}' 不存在。请在当前目录下创建该文件，并至少包含5行文本。")
        exit()

    input_lines = []
    try:
        with open(input_file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < 5:
                    cleaned_line = line.strip()
                    if cleaned_line:
                        input_lines.append(cleaned_line)
                else:
                    break

        if len(input_lines) < 5:
            print(f"⚠️ 输入文件 '{input_file_path}' 只包含 {len(input_lines)} 条非空行（在前5行内）。将只处理这些行。")
        if not input_lines:
            print("❌ 输入文件为空或未能读取到任何有效的非空行（在前5行内）。")
            exit()

    except Exception as e:
        print(f"❌ 读取输入文件失败: {e}")
        exit()

    base_output_directory = "./model_attention4"

    for choice_key, chosen_model_name in models_to_analyze:
        model_short_name = model_short_names[chosen_model_name]
        output_dir = os.path.join(base_output_directory, f"{model_short_name}_attention_analysis_results")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"\n创建输出目录: {output_dir}")

        print(f"\n======== 开始处理模型: {model_short_name} ========")

        for i, input_text in enumerate(input_lines, start=1):
            print(f"\n--- 处理输入 {i}/{len(input_lines)} for {model_short_name} ---")
            print(f"输入文本: \"{input_text[:100]}...\"" if input_text else "输入文本: [Empty Line]")

            analysis_file_path = run_attention_analysis(chosen_model_name, model_short_name, input_text, output_dir, i)

            if analysis_file_path:
                # Call classify_attention_patterns_kmeans with N_CLUSTERS (which is now 4)
                tagged_file_path = classify_attention_patterns_kmeans(analysis_file_path, n_clusters=N_CLUSTERS)
                if tagged_file_path:
                    generate_statistics_mapped_patterns(tagged_file_path)
    # --- Changes end here ---

    print("\n所有模型分析完成！请检查输出目录中的 CSV 和 Excel 文件。")
    end_time = time.time()
    print(f"程序运行时间：{end_time - start_time:.4f} 秒")