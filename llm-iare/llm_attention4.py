import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, T5ForConditionalGeneration, OPTForCausalLM, AutoModelForCausalLM 
from scipy.stats import entropy
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==================== 模型选择配置 (保持不变) ====================
model_choices = {
    "1": "microsoft/codebert-base-mlm",  # CodeBERT
    "2": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",  # PubMedBERT
    "3": "gpt2",  # GPT-2
    "4": "roberta-base",  # RoBERTa
    "5": "t5-encoder",
    "6": "t5-decoder",
    # --- 新增 Qwen2.5 系列 ---
    "7": "Qwen/Qwen2.5-0.5B-Instruct",
    "8": "Qwen/Qwen2.5-1.5B-Instruct",
    "9": "Qwen/Qwen2.5-3B-Instruct",
    "10": "Qwen/Qwen2.5-7B-Instruct",
}

model_short_names = {
    "microsoft/codebert-base-mlm": "CodeBert",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBert",
    "gpt2": "GPT2",
    "roberta-base": "Roberta",
    "t5-encoder": "T5encoder",
    "t5-decoder": "T5decoder",
    # --- Qwen2.5 映射 ---
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
}

# ==================== 第一部分：注意力分析 (已重构) ====================

def load_model_and_tokenizer(model_name_str: str, device: torch.device):
    """
    统一加载模型和 Tokenizer 的逻辑。
    """
    print(f"ℹ️ 正在尝试加载模型 '{model_name_str}'...")
    
    try:
        is_qwen = model_name_str.startswith("Qwen/")
        
        # 针对 T5 模型的特殊加载
        if model_name_str in ["t5-encoder", "t5-decoder"]:
            tok_model_name_to_load = "t5-base"
            tokenizer = AutoTokenizer.from_pretrained(tok_model_name_to_load)
            model = T5ForConditionalGeneration.from_pretrained("t5-base", output_attentions=True, output_hidden_states=True)
            model.to(device) # T5 结构相对固定，手动移到指定 device 依然是常见做法

        # 针对 Qwen 模型的加载 (Decoder-Only, Causal LM)
        elif is_qwen:
            tokenizer = AutoTokenizer.from_pretrained(model_name_str)
            model = AutoModelForCausalLM.from_pretrained(
                model_name_str,
                output_attentions=True,
                output_hidden_states=True,
                device_map="auto",          # 🔥 自动分配到多块 GPU
                torch_dtype=torch.float16,  # 🔥 使用半精度减少显存
                low_cpu_mem_usage=True      # 🔥 避免从 CPU 拷贝大权重导致爆显存
            )
            # **重要修改**：不再调用 model.to(device)，依赖 device_map="auto"

        # 针对其他 Encoder/Decoder/Causal LM 模型
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name_str)
            model = AutoModel.from_pretrained(model_name_str, output_attentions=True, output_hidden_states=True).to(device)

        print("✅ 模型和 Tokenizer 加载成功。")
        
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
                print(f"ℹ️ Model tokenizer had no pad_token, setting pad_token to eos_token.")
            else:
                print(f"⚠️ Model tokenizer has neither pad_token nor eos_token. Padding might not work as expected.")
        
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            if tokenizer.eos_token_id is not None:
                pad_id = tokenizer.eos_token_id
                tokenizer.pad_token_id = pad_id
            else:
                pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                print(f"⚠️ 无法确定 Pad ID，使用 {pad_id}。")

        return model, tokenizer, pad_id

    except Exception as e:
        print(f"❌ 加载模型或 Tokenizer 失败: {e}")
        print("请检查模型名称是否正确，或模型是否支持注意力输出。")
        return None, None, None


def run_analysis_on_loaded_model(model, tokenizer, model_name_str: str, model_short_name: str, input_text: str, output_dir: str, input_number: int, device: torch.device, pad_id: int):
    """
    使用已加载的模型和 Tokenizer 进行注意力分析。
    """
    print(f"\n▶️ 开始对模型 '{model_short_name}' (输入 {input_number}) 进行注意力分析...")
    
    # 确定模型类型以进行特定的输入准备
    is_qwen = model_name_str.startswith("Qwen/")
    is_t5_decoder = model_name_str == "t5-decoder"
    is_t5_encoder = model_name_str == "t5-encoder"
    is_decoder_only = is_qwen or ('gpt' in model_name_str.lower()) or ('opt' in model_name_str.lower())

    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=True, truncation=True, padding=True)
    
    # --- 核心修改：输入准备 ---
    if is_t5_decoder:
        # T5 Decoder 需要一个初始的 decoder_input_ids (通常是 EOS/PAD token)
        # 确保新生成的 tensor 也是 long 类型，与 input_ids 匹配
        decoder_input_ids = torch.tensor([[pad_id] * inputs["input_ids"].shape[1]], dtype=torch.long, device=inputs["input_ids"].device)
        inputs["decoder_input_ids"] = decoder_input_ids
    elif is_qwen or is_decoder_only:
        # Decoder-only 模型，输入IDs已经足够
        pass
    
    # **关键修改**：获取模型所在的实际设备，并确保输入张量在该设备上
    target_device = None
    if hasattr(model, 'device'):
        # 对于 device_map="auto" 的模型，model.device 是一个设备对象（如 cuda:0）
        target_device = model.device
    elif device.type == 'cuda':
        # 对于手动加载到 GPU 的模型
        target_device = device
    
    if target_device:
        # 仅在必要时转移张量
        inputs = {k: v.to(target_device) for k, v in inputs.items()}


    tokens_for_mapping_ids = inputs["input_ids"][0].tolist()
    tokens_for_mapping = tokenizer.convert_ids_to_tokens(tokens_for_mapping_ids)
    print(f"用于分析的序列长度 ({model_short_name}, 输入 {input_number}): {len(tokens_for_mapping)} tokens")

    attentions = None
    attention_type_analyzed = "unknown"

    with torch.no_grad():
        try:
            # 模型调用将自动使用其内部管理的分片（对于 Qwen）或手动放置的设备（对于其他模型）
            outputs = model(**inputs)

            if is_t5_encoder:
                attentions = getattr(outputs, 'encoder_attentions', None)
                attention_type_analyzed = "encoder_attentions"
            elif is_t5_decoder: # T5 Cross-Attention
                attentions = getattr(outputs, 'cross_attentions', None)
                attention_type_analyzed = "cross_attentions (decoder attending to encoder)"
            
            # Qwen 和其他 Causal LM/Encoder-Only 模型 (通常返回 'attentions')
            elif attentions is None:
                attentions = getattr(outputs, 'attentions', None)
            
            if attentions is None or len(attentions) == 0:
                print(f"❌ 未能在模型输出中找到注意力数据 (Checked: attentions, encoder_attentions, cross_attentions). 请确认模型 '{model_short_name}' 的注意力输出属性名。")
                return None
            else:
                print(f"ℹ️ 提取到 {attention_type_analyzed if attention_type_analyzed != 'unknown' else 'self_attentions'} 进行分析。共 {len(attentions)} 层。")

        except Exception as e:
            print(f"❌ 模型前向传播失败: {e}")
            print("请检查模型结构或输入是否正确。")
            return None

    # --- 后续处理逻辑与原代码基本一致，但需要适配模型类型来确定 Q/K 长度 ---
    if not attentions or len(attentions) == 0 or attentions[0] is None or len(attentions[0].shape) < 3:
        print("❌ 注意力数据格式异常，无法处理。")
        return None

    # 尝试从第一个注意力张量中获取 Q/K 长度
    attn_first_layer = attentions[0][0].detach().cpu().numpy()
    if len(attn_first_layer.shape) == 3: # (Heads, Q_Len, K_Len) - 假设Batch=1
        pass
    elif len(attn_first_layer.shape) == 4: # (Batch, Heads, Q_Len, K_Len)
        attn_first_layer = attn_first_layer[0] # 取第一个 Batch
    else:
        print(f"❌ 注意力张量形状异常: {attentions[0][0].shape}. 无法确定序列长度。")
        return None

    seq_len_q = attn_first_layer.shape[1]
    seq_len_kv = attn_first_layer.shape[2]

    if attention_type_analyzed == "cross_attentions (decoder attending to encoder)":
        print(f"⚠️ Analyzing cross-attentions. Query sequence length (decoder): {seq_len_q}, KV sequence length (encoder): {seq_len_kv}.")
        print("  'token_index' refers to decoder token index, 'token' refers to encoder token.")
        pass
    elif seq_len_q != len(tokens_for_mapping):
        print(f"❌ 注意力查询序列长度 ({seq_len_q}) 与 token 映射序列长度 ({len(tokens_for_mapping)}) 不匹配。数据不一致！")
        return None

    records = []
    for layer_idx in tqdm(range(len(attentions)), desc=f"处理注意力层 (输入 {input_number})"):
        attn_layer = attentions[layer_idx]
        
        # 统一处理为 (Batch, Heads, Q_Len, K_Len) 的形式，然后取 Batch=0
        if len(attn_layer.shape) == 3: # (Heads, Q_Len, K_Len) - 假设Batch=1
            attn_data = attn_layer.detach().cpu().numpy()
        elif len(attn_layer.shape) == 4: # (Batch, Heads, Q_Len, K_Len)
            attn_data = attn_layer[0].detach().cpu().numpy() # 取第一个 Batch
        else:
            print(f"\n⚠️ Layer {layer_idx} 注意力数据形状异常: {attn_layer.shape}. 跳过.")
            continue
            
        num_heads = attn_data.shape[0]

        for head in range(num_heads):
            for token_idx_q in range(seq_len_q):
                attn_row = attn_data[head, token_idx_q, :]

                row_sum = np.sum(attn_row)
                # 避免在熵计算中出现全零向量，并添加微小项保证数值稳定性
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
    
    # 确定哪个 token 列表用于 mapping
    if attention_type_analyzed == "cross_attentions (decoder attending to encoder)":
        # 交叉注意力：token_index 对应 decoder_input_ids (Q)，需要 decoder tokens
        if "decoder_input_ids" in inputs:
            decoder_tokens_for_mapping_ids = inputs["decoder_input_ids"][0].tolist()
            decoder_tokens_for_mapping = tokenizer.convert_ids_to_tokens(decoder_tokens_for_mapping_ids)
            df["token"] = df["token_index"].apply(lambda x: decoder_tokens_for_mapping[x] if x < len(decoder_tokens_for_mapping) else "[INVALID_TOKEN_INDEX]")
            print("ℹ️ For cross-attention, 'token' column now maps to decoder tokens (Query side).")
        else:
            df["token"] = "[DECODER_TOKEN_MAPPING_UNAVAILABLE]"
            print("❌ Could not get decoder tokens for mapping.")
    else:
        # 自注意力：token_index 对应 input_ids (Q/K 都是)
        df["token"] = df["token_index"].apply(lambda x: tokens_for_mapping[x] if x < len(tokens_for_mapping) else "[INVALID_TOKEN_INDEX]")
        print("ℹ️ For self-attention, 'token' column maps to input tokens (Query side).")

    output_csv_path = os.path.join(output_dir, f"{model_short_name}_input_{input_number}_attention_analysis.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"✅ 注意力分析完成 (输入 {input_number})，结果保存为 {output_csv_path}")
    return output_csv_path

# ==================== 第二部分：注意力分类 (K-Means 映射) (保持不变) ====================
def classify_attention_patterns_kmeans_mapped(analysis_csv_path: str, n_clusters: int = 4):
    """
    读取注意力分析数据，使用 K-Means 对注意力模式进行聚类，并将簇标签映射到预设模式名称。
    """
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
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_features)
        print(f"✅ K-Means 聚类完成 ({n_clusters} 簇)。")
    except Exception as e:
        print(f"❌ K-Means 聚类失败: {e}")
        return None

    centroids_scaled = kmeans.cluster_centers_
    centroids_original_scale = scaler.inverse_transform(centroids_scaled)

    # 针对4个簇的注意力模式名称和映射逻辑
    cluster_characteristics = []
    for i in range(n_clusters):
        cluster_characteristics.append({
            "cluster_id": i,
            "attention_max": centroids_original_scale[i][1], # Max Attention 是第二个特征
            "attention_entropy": centroids_original_scale[i][0] # Attention Entropy 是第一个特征
        })

    # 排序策略：首先按 Max Attention 降序，然后按 Attention Entropy 升序
    sorted_clusters_by_pattern = sorted(
        cluster_characteristics,
        key=lambda x: (x["attention_max"], -x["attention_entropy"]),   
        reverse=True   
    )

    # 定义4个注意力模式名称，从“最集中”到“最分散”
    pattern_names = ["Focused", "center", "middle", "balanced"]

    cluster_to_pattern_map = {}
    for i, cluster_info in enumerate(sorted_clusters_by_pattern):
        cluster_to_pattern_map[cluster_info["cluster_id"]] = pattern_names[i]

    print("K-Means 簇到模式名称的映射:")
    for cluster_id, pattern_name in cluster_to_pattern_map.items():
        centroid_original = centroids_original_scale[cluster_id]
        print(f" 簇 {cluster_id} (Max: {centroid_original[1]:.4f}, Entropy: {centroid_original[0]:.4f}) -> '{pattern_name}'")

    df["attention_pattern"] = "unclustered"
    mapped_patterns = pd.Series([cluster_to_pattern_map.get(label, "unclustered") for label in cluster_labels], index=indices_used)
    df.loc[indices_used, "attention_pattern"] = mapped_patterns

    # 确保 'attention_pattern' 列是 Categorical 类型并设置了正确的顺序
    final_categories = [name for name in pattern_names if name in df['attention_pattern'].unique()]
    if 'unclustered' in df['attention_pattern'].unique():
        final_categories.append('unclustered')
        
    df['attention_pattern'] = pd.Categorical(df['attention_pattern'], categories=final_categories, ordered=True)

    tagged_csv_path = analysis_csv_path.replace("_attention_analysis.csv", f"_attention_kmeans_{n_clusters}_tagged.csv")
    df.to_csv(tagged_csv_path, index=False)

    plt.figure(figsize=(12, 10))
    plt.rcParams.update({'font.size': 28})
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']

    df_plot = df.dropna(subset=features).copy()
    if "attention_pattern" in df_plot.columns:
        existing_categories = [cat for cat in pattern_names + ['unclustered'] if cat in df_plot['attention_pattern'].cat.categories]
        
        sns.scatterplot(data=df_plot, x="attention_entropy", y="attention_max",
                         hue="attention_pattern", palette="viridis", alpha=0.9, s=200,
                         hue_order=existing_categories)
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


# ==================== 第三部分：统计与输出 (保持不变) ====================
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
        print("❌ DataFrame 中未找到 'layer' 列。无法进行分层统计。")
        if classification_col in df.columns:
            total_counts = df[classification_col].value_counts().sort_index()
            total_ratios = (total_counts / total_counts.sum() * 100).round(2)
            total_summary = pd.DataFrame({
                "Total Count": total_counts,
                "Total Ratio (%)": total_ratios
            })
            excel_output_path = tagged_csv_path.replace("_attention_kmeans_tagged.csv", "_attention_kmeans_overall.xlsx")
            
            with pd.ExcelWriter(excel_output_path) as writer:
                total_summary.to_excel(writer, sheet_name="Overall Patterns")
            print(f"✅ 总体统计完成，结果保存到 {excel_output_path}")
        else:
            print(f"❌ DataFrame 中未找到聚类结果列 '{classification_col}'。无法进行统计。")
        return

    if classification_col in df.columns:
        pattern_names = ["Focused", "center", "middle", "balanced"]
        all_unique_patterns = sorted(df[classification_col].unique())
        
        ordered_cols = [p for p in pattern_names if p in all_unique_patterns]
        if 'unclustered' in all_unique_patterns:
            ordered_cols.append('unclustered')

        layer_pattern_counts = df.groupby(["layer", classification_col]).size().unstack(fill_value=0)

        for pattern in ordered_cols:
            if pattern not in layer_pattern_counts.columns:
                layer_pattern_counts[pattern] = 0
        
        layer_pattern_counts = layer_pattern_counts[ordered_cols]

        layer_totals = layer_pattern_counts.sum(axis=1)
        layer_pattern_ratios = layer_pattern_counts.div(layer_totals.replace(0, np.nan), axis=0) * 100
        layer_pattern_ratios = layer_pattern_ratios.round(2).fillna(0)

        summary_cols = []
        for base_col in ordered_cols:
            summary_cols.append(base_col)
            summary_cols.append(f"{base_col}_rate")

        summary = pd.concat([layer_pattern_counts, layer_pattern_ratios.rename(columns=lambda x: f"{x}_rate")], axis=1)
        summary = summary[summary_cols]

        total_counts = df[classification_col].value_counts().reindex(ordered_cols, fill_value=0)
        total_ratios = (total_counts / total_counts.sum() * 100).round(2)
        total_summary = pd.DataFrame({
            "Total Count": total_counts,
            "Total Ratio (%)": total_ratios
        })

        excel_output_path = tagged_csv_path.replace("_attention_kmeans_tagged.csv", "_attention_kmeans_per_layer.xlsx")
        # 兼容旧版本文件名的清理
        excel_output_path = excel_output_path.replace("_attention_kmeans_3_tagged.csv", "_attention_kmeans_per_layer.xlsx")
        excel_output_path = excel_output_path.replace("_attention_kmeans_4_tagged.csv", "_attention_kmeans_per_layer.xlsx")


        with pd.ExcelWriter(excel_output_path) as writer:
            summary.to_excel(writer, sheet_name="Per Layer Patterns")
            total_summary.to_excel(writer, sheet_name="Overall Patterns")

        print(f"✅ 统计完成（层编号已调整为1-based），结果保存到 {excel_output_path}")
    else:
        print(f"❌ DataFrame 中未找到 '{classification_col}' 列。无法进行统计。")

# ==================== 主程序 (已修改以避免 OOM) ====================
if __name__ == "__main__":
    print("欢迎使用 Transformer 模型注意力分析工具 (K-Means 聚类并映射版本)！")
    print("请选择要分析的模型：")

    model_options_list = sorted(model_choices.keys(), key=lambda x: int(x) if x.isdigit() else x)

    for option in model_options_list:
        short_name = model_short_names[model_choices[option]]
        print(f"  {option}: {short_name}")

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

    if not os.path.exists(input_directory):
        os.makedirs(input_directory)
        print(f"创建了输入目录: {input_directory}")
        
    if not os.path.exists(input_file_path):
        print(f"❌ 输入文件 '{input_file_path}' 不存在。请创建该文件并至少包含10行文本。")
        print(f"--- 建议创建文件: {input_file_path} ---")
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

    if not any(input_lines):
        print("❌ 输入文件为空或未能读取任何有效行。")
        exit()

    base_output_directory = "./model_attention4"
    output_dir = os.path.join(base_output_directory, f"{model_short_name}_attention_analysis_results")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")

    # ==================== 💥 优化点 1: 模型一次性加载到 GPU 💥 ====================
    # 明确设备，主要用于非 Qwen 模型的 .to() 操作，Qwen 模型内部处理
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, pad_id = load_model_and_tokenizer(chosen_model_name, device)
    
    if model is None or tokenizer is None:
        print("程序因模型加载失败而终止。")
        exit()
    # ==========================================================================


    print(f"\n开始处理 {len(input_lines)} 行输入文本...")
    for i, input_text in enumerate(input_lines, start=1):
        if not input_text:
            print(f"\n跳过处理输入 {i}：文本为空。")
            continue

        print(f"\n--- 处理输入 {i}/{len(input_lines)} ---")
        print(f"输入文本: \"{input_text[:100]}...\"")

        # ⚠️ 优化点 2: 调用新的分析函数，复用已加载的模型
        analysis_file_path = run_analysis_on_loaded_model(
            model, tokenizer, chosen_model_name, model_short_name, 
            input_text, output_dir, i, device, pad_id
        )

        if analysis_file_path:
            # 将 n_clusters 设置为 4
            tagged_file_path = classify_attention_patterns_kmeans_mapped(analysis_file_path, n_clusters=4)
            if tagged_file_path:
                generate_statistics_mapped_patterns(tagged_file_path)

    # ==================== 💥 优化点 3: 脚本结束时释放资源 💥 ====================
    del model
    del tokenizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print("\n所有分析结束，模型资源已释放。")
    # ==========================================================================

    print("\n所有输入文本的分析流程结束。")