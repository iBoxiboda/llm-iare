import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, T5ForConditionalGeneration
from scipy.stats import entropy
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==================== 模型选择配置 ====================

model_choices = {
    "1": "microsoft/codebert-base-mlm",  # CodeBERT
    "2": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",  # PubMedBERT
    "3": "gpt2",  # GPT-2
    "4": "roberta-base",  # RoBERTa
    "5": "t5-encoder",
    "6": "t5-decoder",
}

model_short_names = {
    "microsoft/codebert-base-mlm": "CodeBert",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBert",
    "gpt2": "GPT2",
    "roberta-base": "Roberta",
    "t5-encoder": "T5encoder",
    "t5-decoder": "T5decoder"
}

# ==================== 第一部分：注意力分析 ====================
def run_attention_analysis(model_name_str: str, model_short_name: str, input_text: str, output_dir: str, input_number: int):
    """
    加载指定模型，进行注意力分析并保存原始数据。
    支持 T5 模型的编码器和解码器 (交叉注意力) 分析。
    """
    print(f"\n▶️ 开始对模型 '{model_short_name}' (输入 {input_number}) 进行注意力分析...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    try:
        tok_model_name_to_load = "t5-base" if model_name_str in ["t5-encoder", "t5-decoder"] else model_name_str
        tokenizer = AutoTokenizer.from_pretrained(tok_model_name_to_load)

        if model_name_str in ["t5-encoder", "t5-decoder"]:
            model = T5ForConditionalGeneration.from_pretrained("t5-base", output_attentions=True, output_hidden_states=True)
        else:
            model = AutoModel.from_pretrained(model_name_str, output_attentions=True, output_hidden_states=True)

        model.to(device)
        model.eval()
        print("✅ 模型和 Tokenizer 加载成功。")

    except Exception as e:
        print(f"❌ 加载模型或 Tokenizer 失败: {e}")
        print("请检查模型名称是否正确，或模型是否支持注意力输出。")
        return None

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            print(f"ℹ️ Model '{model_short_name}' tokenizer had no pad_token, setting pad_token to eos_token.")
        else:
            print(f"⚠️ Model '{model_short_name}' tokenizer has neither pad_token nor eos_token. Padding might not work as expected.")
            pass

    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=True, truncation=True, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if model_name_str in ["t5-encoder", "t5-decoder"]:
        decoder_input_ids = torch.tensor([[tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id]], device=device)
        inputs["decoder_input_ids"] = decoder_input_ids

    tokens_for_mapping_ids = inputs["input_ids"][0].tolist()
    tokens_for_mapping = tokenizer.convert_ids_to_tokens(tokens_for_mapping_ids)
    print(f"用于分析的序列长度 ({model_short_name}, 输入 {input_number}): {len(tokens_for_mapping)} tokens")

    attentions = None
    attention_type_analyzed = "unknown"

    with torch.no_grad():
        try:
            outputs = model(**inputs)

            if model_name_str == "t5-encoder":
                attentions = getattr(outputs, 'encoder_attentions', None)
                attention_type_analyzed = "encoder_attentions"
            elif model_name_str == "t5-decoder":
                attentions = getattr(outputs, 'cross_attentions', None)
                attention_type_analyzed = "cross_attentions (decoder attending to encoder)"
            else:
                attentions = getattr(outputs, 'attentions', getattr(outputs, 'encoder_attentions', getattr(outputs, 'decoder_attentions', None)))
                if hasattr(outputs, 'attentions') and outputs.attentions is not None:
                    attention_type_analyzed = "attentions"
                elif hasattr(outputs, 'encoder_attentions') and outputs.encoder_attentions is not None:
                    attention_type_analyzed = "encoder_attentions (non-T5)"
                elif hasattr(outputs, 'decoder_attentions') and outputs.decoder_attentions is not None:
                    attention_type_analyzed = "decoder_attentions (self-attention, non-T5)"

            if attentions is None:
                print(f"❌ 未能在模型输出中找到注意力数据 ({attention_type_analyzed} was checked). 请确认模型 '{model_short_name}' 是否支持 output_attentions=True 或其输出结构与预期不符。")
                return None
            else:
                print(f"ℹ️ 提取到 {attention_type_analyzed} 进行分析。")

        except Exception as e:
            print(f"❌ 模型前向传播失败: {e}")
            print("可能是模型结构与预期的注意力输出格式不符。请尝试其他模型。")
            return None

    records = []
    if not attentions or len(attentions) == 0 or attentions[0] is None or len(attentions[0].shape) < 3:
        print("❌ 注意力数据格式异常，无法处理。")
        return None

    seq_len_q = attentions[0][0].shape[1]
    seq_len_kv = attentions[0][0].shape[2]

    if attention_type_analyzed == "cross_attentions (decoder attending to encoder)":
        print(f"⚠️ Analyzing cross-attentions. Query sequence length (decoder): {seq_len_q}, KV sequence length (encoder): {seq_len_kv}.")
        print("    'token_index' refers to decoder token index, 'token' refers to encoder token.")
        pass
    elif seq_len_q != len(tokens_for_mapping):
        print(f"❌ 注意力查询序列长度 ({seq_len_q}) 与 token 映射序列长度 ({len(tokens_for_mapping)}) 不匹配。数据不一致！")
        return None

    for layer_idx in tqdm(range(len(attentions)), desc=f"处理注意力层 (输入 {input_number})"):
        attn_layer = attentions[layer_idx]
        if len(attn_layer.shape) != 4:
            print(f"\n⚠️ Layer {layer_idx} 注意力数据形状异常: {attn_layer.shape}. 跳过.")
            continue

        attn_data = attn_layer[0].detach().cpu().numpy()
        num_heads = attn_data.shape[0]

        for head in range(num_heads):
            for token_idx_q in range(seq_len_q):
                attn_row = attn_data[head, token_idx_q, :]

                row_sum = np.sum(attn_row)
                attn_entropy = entropy(attn_row + 1e-9, base=2) if row_sum > 1e-9 else 0
                attn_max = np.max(attn_row) if row_sum > 1e-9 else 0
                attn_std = np.std(attn_row) if row_sum > 1e-9 else 0

                records.append({
                    "layer": layer_idx,
                    "head": head,
                    "token_index": token_idx_q,
                    "attention_entropy": attn_entropy,
                    "attention_max": attn_max,
                    "attention_std": attn_std
                })

    df = pd.DataFrame(records)
    if attention_type_analyzed == "cross_attentions (decoder attending to encoder)":
        if "decoder_input_ids" in inputs:
            decoder_tokens_for_mapping_ids = inputs["decoder_input_ids"][0].tolist()
            decoder_tokens_for_mapping = tokenizer.convert_ids_to_tokens(decoder_tokens_for_mapping_ids)
            df["token"] = df["token_index"].apply(lambda x: decoder_tokens_for_mapping[x] if x < len(decoder_tokens_for_mapping) else "[INVALID_TOKEN_INDEX]")
            print("ℹ️ For cross-attention, 'token' column now maps to decoder tokens.")
        else:
            df["token"] = "[DECODER_TOKEN_MAPPING_UNAVAILABLE]"
            print("❌ Could not get decoder tokens for mapping.")
    else:
        df["token"] = df["token_index"].apply(lambda x: tokens_for_mapping[x] if x < len(tokens_for_mapping) else "[INVALID_TOKEN_INDEX]")
        print("ℹ️ For self-attention, 'token' column maps to input tokens.")

    output_csv_path = os.path.join(output_dir, f"{model_short_name}_input_{input_number}_attention_analysis.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"✅ 注意力分析完成 (输入 {input_number})，结果保存为 {output_csv_path}")
    return output_csv_path

# ==================== 第二部分：注意力分类 (使用 K-Means 并映射标签) ====================
def classify_attention_patterns_kmeans_mapped(analysis_csv_path: str, n_clusters: int = 5):
    """
    读取注意力分析数据，使用 K-Means 对注意力模式进行聚类，并将簇标签映射到预设模式名称。
    同时将图表保存为 PDF 格式，并增大字体。
    此版本已修改为支持5个簇的映射。
    """
    if n_clusters != 5:
        print(f"⚠️ 警告: 函数被调用时 n_clusters={n_clusters}，但代码中的模式名称映射逻辑是为 5 个簇设计的。")
    
    if not os.path.exists(analysis_csv_path):
        print(f"❌ 注意力分析文件 '{analysis_csv_path}' 不存在。跳过聚类。")
        return None

    print(f"\n▶️ 开始对文件 '{analysis_csv_path}' 进行注意力模式 K-Means 聚类 ({n_clusters} 簇) 并映射...")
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
        # ⚠️ 确保这里使用传入的 n_clusters (应为 5)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_features)
        print(f"✅ K-Means 聚类完成 ({n_clusters} 簇)。")
    except Exception as e:
        print(f"❌ K-Means 聚类失败: {e}")
        return None

    centroids_scaled = kmeans.cluster_centers_
    centroids_original_scale = scaler.inverse_transform(centroids_scaled)

    # 针对 n_clusters 个簇的注意力模式名称和映射逻辑
    # 创建一个包含簇ID、Max、Entropy的列表，用于排序
    cluster_characteristics = []
    for i in range(n_clusters):
        cluster_characteristics.append({
            "cluster_id": i,
            "attention_max": centroids_original_scale[i][1], # Max Attention 是第二个特征
            "attention_entropy": centroids_original_scale[i][0] # Attention Entropy 是第一个特征
        })

    # 自定义排序函数，优先按 Max 降序，次优先按 Entropy 升序
    # 这样高的Max和低的Entropy的簇会排在前面，代表更集中的模式
    sorted_clusters_by_pattern = sorted(
        cluster_characteristics,
        key=lambda x: (x["attention_max"], -x["attention_entropy"]), # Max降序，Entropy升序（因为我们想低的Entropy代表更集中）
        reverse=True # 整体降序
    )
    
    # 定义 5 个注意力模式名称，从“最集中”到“最分散”
    # 如果 n_clusters 不是 5，这里会有问题，但我们预期 n_clusters=5
    if n_clusters == 5:
        pattern_names = ["Highly Focused", "Focused", "Intermediate", "Diffuse", "Balanced"]
    else:
        # 如果不是 5 个簇，使用默认命名并警告
        pattern_names = [f"Cluster_{i+1}" for i in range(n_clusters)]
        print(f"⚠️ 警告: 簇数 n_clusters={n_clusters}，使用默认模式名称: {pattern_names}")

    cluster_to_pattern_map = {}
    for i, cluster_info in enumerate(sorted_clusters_by_pattern):
        # 如果 i 超过了 pattern_names 的长度，会报错，这表明 n_clusters 与 pattern_names 数量不一致
        if i < len(pattern_names):
            cluster_to_pattern_map[cluster_info["cluster_id"]] = pattern_names[i]
        else:
            cluster_to_pattern_map[cluster_info["cluster_id"]] = f"Unmapped_Cluster_{i}"
            
    print("K-Means 簇到模式名称的映射:")
    for cluster_id, pattern_name in cluster_to_pattern_map.items():
        centroid_original = centroids_original_scale[cluster_id]
        print(f" 簇 {cluster_id} (Max: {centroid_original[1]:.4f}, Entropy: {centroid_original[0]:.4f}) -> '{pattern_name}'")

    df["attention_pattern"] = "unclustered"
    mapped_patterns = pd.Series([cluster_to_pattern_map.get(label, "unmapped") for label in cluster_labels], index=indices_used)
    df.loc[indices_used, "attention_pattern"] = mapped_patterns

    # 确保 'attention_pattern' 列是 Categorical 类型并设置了正确的顺序，
    # 这样 seaborn 就能自动按照这个顺序来绘制图例。
    df['attention_pattern'] = pd.Categorical(df['attention_pattern'], categories=pattern_names, ordered=True)

    tagged_csv_path = analysis_csv_path.replace("_attention_analysis.csv", f"_attention_kmeans_{n_clusters}_tagged.csv")
    df.to_csv(tagged_csv_path, index=False)

    plt.figure(figsize=(12, 10))
    plt.rcParams.update({'font.size': 28})
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']

    df_plot = df.dropna(subset=features).copy()
    if "attention_pattern" in df_plot.columns:
        # 使用 hue_order 参数明确指定图例的显示顺序
        sns.scatterplot(data=df_plot, x="attention_entropy", y="attention_max",
                        hue="attention_pattern", palette="viridis", alpha=0.9, s=200,
                        hue_order=pattern_names) # 这里是关键修改
    else:
        print("❌ 'attention_pattern' 列不存在，无法绘制聚类散点图。")
        print(f"✅ 注意力 K-Means 聚类并映射完成，结果保存在 {tagged_csv_path}")
        return tagged_csv_path

    filename = os.path.basename(analysis_csv_path)
    parts = filename.split("_attention_analysis")[0].split("_input_")
    model_short_name = parts[0]
    input_number_str = parts[1] if len(parts) > 1 else "N/A"

    plt.title(f"Attention Pattern Analysis (K-Means)\nModel: {model_short_name}, Input: {input_number_str}, Clusters: {n_clusters}", fontsize=30)
    plt.xlabel("Attention Entropy (bits)", fontsize=28)
    plt.ylabel("Max Attention Weight", fontsize=28)
    plt.grid(True)
    plt.legend(title="Pattern Type", fontsize=24, title_fontsize=28)
    plt.tight_layout()

    plot_pdf_path = analysis_csv_path.replace("_attention_analysis.csv", f"_attention_kmeans_{n_clusters}_plot.pdf")
    plt.savefig(plot_pdf_path)
    plt.close()

    print(f"✅ 注意力 K-Means 聚类并映射完成，结果保存在 {tagged_csv_path} 和 {plot_pdf_path}")
    return tagged_csv_path


# ==================== 第三部分：统计与输出 ====================
def generate_statistics_mapped_patterns(tagged_csv_path: str):
    """
    读取映射后的注意力数据，生成统计报告并保存到 Excel 文件。
    """
    if not os.path.exists(tagged_csv_path):
        print(f"❌ 映射后的注意力文件 '{tagged_csv_path}' 不存在。跳过统计。")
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
            # 简化 Excel 文件命名逻辑，不再硬编码簇数
            excel_output_path = tagged_csv_path.replace("_attention_kmeans_4_tagged.csv", "_attention_kmeans_overall.xlsx").replace("_attention_kmeans_3_tagged.csv", "_attention_kmeans_overall.xlsx").replace("_attention_kmeans_5_tagged.csv", "_attention_kmeans_overall.xlsx")
            if "_attention_kmeans_" in excel_output_path and "_tagged.csv" in tagged_csv_path:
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

        # 简化 Excel 文件命名逻辑，不再硬编码簇数
        excel_output_path = tagged_csv_path.replace("_attention_kmeans_4_tagged.csv", "_attention_kmeans_per_layer.xlsx").replace("_attention_kmeans_3_tagged.csv", "_attention_kmeans_per_layer.xlsx").replace("_attention_kmeans_5_tagged.csv", "_attention_kmeans_per_layer.xlsx")
        if "_attention_kmeans_" in excel_output_path and "_tagged.csv" in tagged_csv_path:
            excel_output_path = tagged_csv_path.replace("_tagged.csv", "_per_layer.xlsx")

        with pd.ExcelWriter(excel_output_path) as writer:
            summary.to_excel(writer, sheet_name="Per Layer Patterns")
            total_summary.to_excel(writer, sheet_name="Overall Patterns")

        print(f"✅ 统计完成（层编号已调整为1-based），结果保存到 {excel_output_path}")
    else:
        print(f"❌ DataFrame 中未找到 '{classification_col}' 列。无法进行统计。")

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("欢迎使用 Transformer 模型注意力分析工具 (K-Means 聚类并映射版本)！")
    print("请选择要分析的模型：")

    model_options_list = list(model_choices.keys())
    model_options_list.sort(key=int)

    for option in model_options_list:
        print(f"  {option}: {model_choices[option]} ({model_short_names[model_choices[option]]})")

    while True:
        choice = input(f"请输入选项编号 (1-{len(model_choices)}): ").strip()
        if choice in model_choices:
            chosen_model_name = model_choices[choice]
            model_short_name = model_short_names[chosen_model_name]
            break
        else:
            print("输入无效，请重新输入。")

    input_directory = "./model_inputs"
    input_file_path = os.path.join(input_directory, f"{model_short_name}_input.txt")

    if not os.path.exists(input_file_path):
        print(f"❌ 输入文件 '{input_file_path}' 不存在。请创建该文件并至少包含10行文本。")
        exit()

    input_lines = []
    try:
        with open(input_file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < 10:
                    input_lines.append(line.strip())
                else:
                    break
        if len(input_lines) < 10:
            print(f"⚠️ 输入文件 '{input_file_path}' 只包含 {len(input_lines)} 行。将只处理这些行。")
    except Exception as e:
        print(f"❌ 读取输入文件失败: {e}")
        exit()

    if not input_lines:
        print("❌ 输入文件为空或未能读取任何有效行。")
        exit()

    base_output_directory = "./model_attention5" # 📂 建议修改输出文件夹名称以区分簇数
    output_dir = os.path.join(base_output_directory, f"{model_short_name}_attention_analysis_results")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")

    print(f"\n开始处理 {len(input_lines)} 行输入文本...")
    for i, input_text in enumerate(input_lines, start=1):
        if not input_text:
            print(f"\n跳过处理输入 {i}：文本为空。")
            continue

        print(f"\n--- 处理输入 {i}/{len(input_lines)} ---")
        print(f"输入文本: \"{input_text[:100]}...\"")

        analysis_file_path = run_attention_analysis(chosen_model_name, model_short_name, input_text, output_dir, i)

        if analysis_file_path:
            # 核心修改：将 n_clusters 设置为 5
            tagged_file_path = classify_attention_patterns_kmeans_mapped(analysis_file_path, n_clusters=5)
            if tagged_file_path:
                generate_statistics_mapped_patterns(tagged_file_path)

    print("\n所有输入文本的分析流程结束。")