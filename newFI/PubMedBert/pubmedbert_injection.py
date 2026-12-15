import torch
import os
import random
from typing import Dict, Any, List, Optional
import torch.nn as nn
from transformers import AutoModelForMaskedLM, AutoTokenizer, BertForMaskedLM

# --- 导入 FaultInjector ---
try:
    from fault_injector import FaultInjector
except ImportError:
    print("错误: 无法导入 FaultInjector。请确保 'fault_injector.py' 文件与本文件在同一目录下。")
    exit()

# --- 配置 ---
MODEL_PATH = "./pubmedbert_models"  # ✅ 本地模型目录
INPUTS_FILE = "./pubmedbert_inputs.txt"
LOGS_DIR = "./pubmedbert_logs/"
NUM_RUNS_PER_INPUT = 1000

# BERT Block 内部的线性层阶段定义（基于 BERT 结构）
INJECTABLE_MODULE_STAGES = {
    "attention.self.query": "Q",
    "attention.self.key": "K",
    "attention.self.value": "V",
    "attention.output.dense": "O",
    "intermediate.dense": "F1",
    "output.dense": "F2",
}

def get_all_injectable_targets(model: BertForMaskedLM) -> List[Dict[str, Any]]:
    """
    遍历模型结构，获取所有可注入模块：包括 Embeddings, LayerNorms, Linear layers, 和 Head。
    """
    targets = []
    
    if not hasattr(model, 'bert') or not hasattr(model.bert, 'encoder'):
        print("错误: 模型结构不符合预期的 BERT/Encoder 格式。")
        return targets

    backbone = model.bert
    encoder = model.bert.encoder
    NUM_LAYERS = len(encoder.layer)

    # --- A. 注入 Embedding 层 (Layer ID = -1) ---
    EMB_LAYER_IDX = -1 
    
    # 查找 Embedding 模块及其 LayerNorm
    if hasattr(backbone, "embeddings"):
        emb = backbone.embeddings
        if hasattr(emb, "word_embeddings"):
            targets.append({"module": emb.word_embeddings, "stage": "EMB_WORD", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "embeddings.word_embeddings"})
        if hasattr(emb, "position_embeddings"):
            targets.append({"module": emb.position_embeddings, "stage": "EMB_POS", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "embeddings.position_embeddings"})
        if hasattr(emb, "token_type_embeddings"):
            targets.append({"module": emb.token_type_embeddings, "stage": "EMB_TYPE", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "embeddings.token_type_embeddings"})
        
        # 初始 LayerNorm
        if hasattr(emb, "LayerNorm"):
            targets.append({"module": emb.LayerNorm, "stage": "LN_EMB", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "embeddings.LayerNorm"})


    # --- B. 注入 Transformer Layer 内部的模块 ---
    for layer_idx, layer in enumerate(encoder.layer):
        # 1. 注入核心的线性层
        for sub_module_name, stage in INJECTABLE_MODULE_STAGES.items():
            try:
                module = layer.get_submodule(sub_module_name)
                targets.append({
                    "module": module,
                    "stage": stage,
                    "layer_idx": layer_idx,
                    "hook_type": "forward",
                    "sub_module_name": f"layer.{layer_idx}.{sub_module_name}" 
                })
            except Exception:
                continue

        # 2. 注入 Block 内的 LayerNorms
        for name, module in layer.named_modules():
            if isinstance(module, nn.LayerNorm):
                # 检查 LayerNorm 类型
                if name.endswith("attention.output.LayerNorm"):
                    stage = "ATTN_LN"
                elif name.endswith("output.LayerNorm"):
                    stage = "FFN_LN"
                else:
                    continue
                
                targets.append({
                    "module": module, 
                    "stage": stage, 
                    "layer_idx": layer_idx, 
                    "hook_type": "forward",
                    "sub_module_name": f"layer.{layer_idx}.{name}"
                })

    
    # --- C. 注入 MLM Head 相关的模块 ---
    HEAD_LAYER_IDX = NUM_LAYERS 
    if hasattr(model, "cls") and hasattr(model.cls, "predictions"):
        preds = model.cls.predictions
        # Transform Dense (Linear)
        if hasattr(preds.transform, "dense"):
             targets.append({"module": preds.transform.dense, "stage": "HEAD_T_D", "layer_idx": HEAD_LAYER_IDX, "hook_type": "forward", "sub_module_name": "cls.predictions.transform.dense"})
        # Transform LayerNorm
        if hasattr(preds.transform, "LayerNorm"):
             targets.append({"module": preds.transform.LayerNorm, "stage": "HEAD_T_LN", "layer_idx": HEAD_LAYER_IDX, "hook_type": "forward", "sub_module_name": "cls.predictions.transform.LayerNorm"})
        # Decoder (Linear/Embedding)
        if hasattr(preds, "decoder"):
             targets.append({"module": preds.decoder, "stage": "HEAD_DECODER", "layer_idx": HEAD_LAYER_IDX, "hook_type": "forward", "sub_module_name": "cls.predictions.decoder"})
        
    return targets


def setup_and_run():
    # 1. 检查输入文件和创建目录
    print(f"检查输入文件: {INPUTS_FILE}")
    if not os.path.isfile(INPUTS_FILE):
        print(f"错误: 文件 '{INPUTS_FILE}' 未找到。创建一个示例输入文件...")
        with open(INPUTS_FILE, 'w', encoding='utf-8') as f:
            f.write("Patients with severe pneumonia often present with [MASK] and low oxygen saturation.\n")
            f.write("A newly discovered gene mutation is linked to increased susceptibility to [MASK] diseases.\n")

    os.makedirs(LOGS_DIR, exist_ok=True)
    print(f"日志目录已创建或已存在: {LOGS_DIR}")

    # 2. 加载输入文本
    with open(INPUTS_FILE, 'r', encoding='utf-8') as f:
        input_texts = [line.strip() for line in f if line.strip()]
    print(f"已加载 {len(input_texts)} 个输入文本。")

    # 3. 加载本地 PubMedBERT 模型和分词器
    print(f"\n加载本地模型和分词器: {MODEL_PATH} ...")
    try:
        model: BertForMaskedLM = AutoModelForMaskedLM.from_pretrained(MODEL_PATH, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print(f"✅ 模型成功加载自本地路径 '{MODEL_PATH}'，运行在 {device} 上。")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 4. 获取所有可注入模块
    all_targets = get_all_injectable_targets(model)
    if not all_targets:
        print("错误: 未找到可注入的 BERT 模块。")
        return
    print(f"找到 {len(all_targets)} 个可注入模块。")
    
    # 提取所有唯一的阶段名称
    all_unique_stages = list(set(t['stage'] for t in all_targets))


    # 5. 初始化注入器
    global_log_path = os.path.join(LOGS_DIR, "pubmedbert_injection_log.csv")
    injector = FaultInjector(
        model=model,
        output_csv_path=global_log_path,
        inject_mode="single",
        inject_stages=all_unique_stages # 使用动态提取的阶段列表
    )

    global_sdc_count = 0
    global_total_runs = 0

    # 6. 遍历输入执行故障注入
    print("\n开始故障注入测试 (全随机注入)...")
    injector._remove_all_hooks() # 确保清除所有钩子
    
    try:
        for input_text in input_texts:
            if tokenizer.mask_token not in input_text and "[MASK]" not in input_text:
                print(f"警告: 输入不含 [MASK]，跳过: {input_text[:30]}...")
                continue

            # 标准化 MASK token
            text_to_encode = input_text.replace("[MASK]", tokenizer.mask_token)

            print(f"\n--- 测试输入: '{text_to_encode[:50]}...' ---")
            encoded_input = tokenizer.encode_plus(
                text_to_encode,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=512
            )
            input_ids = encoded_input['input_ids'].to(device)
            attention_mask = encoded_input['attention_mask'].to(device)
            
            # 查找 MASK token 的索引
            masked_indices = torch.where(input_ids == tokenizer.mask_token_id)
            if masked_indices[1].numel() == 0:
                 print(f"无法找到 mask token ({tokenizer.mask_token})，跳过输入: {input_text}")
                 continue
            masked_token_index = masked_indices[1].item()


            # 无故障推理 (基线)
            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits[0, masked_token_index, :]
                base_pred_id = torch.argmax(logits).item()
                base_pred_token = tokenizer.decode([base_pred_id], skip_special_tokens=True)

            print(f"原始预测: '{base_pred_token}'")

            # 故障注入
            sdc_count_input = 0
            for run_id in range(NUM_RUNS_PER_INPUT):
                target = random.choice(all_targets)
                
                # 1. 动态设置 Hook
                injector._remove_all_hooks()
                injector.set_injection_target(
                    module_name_or_module=target["module"],
                    stage=target["stage"],
                    hook_type=target["hook_type"],
                    context_info={"layer_idx": target["layer_idx"]}
                )

                injector.reset_run_state()
                injector.enable()

                try:
                    # 2. 注入推理
                    with torch.no_grad():
                        faulty_outputs = model(input_ids, attention_mask=attention_mask)
                        faulty_logits = faulty_outputs.logits[0, masked_token_index, :]
                        faulty_pred_id = torch.argmax(faulty_logits).item()
                        faulty_pred_token = tokenizer.decode([faulty_pred_id], skip_special_tokens=True)
                except Exception as e:
                    print(f"Run {run_id} 发生错误: {e}")
                    faulty_pred_id = -1
                    faulty_pred_token = "ERROR"
                    injector.disable()
                    continue
                finally:
                    injector.disable()

                # 3. 记录
                is_sdc = (base_pred_id != faulty_pred_id)
                if is_sdc:
                    global_sdc_count += 1
                    sdc_count_input += 1

                log_run_id = f"input_{input_texts.index(input_text)}_{run_id}"

                injector.log_sdc_info(
                    run_id=log_run_id,
                    input_text=input_text,
                    original_next_token=base_pred_token,
                    faulty_next_token=faulty_pred_token,
                    is_sdc=is_sdc,
                    layer_idx=target["layer_idx"],
                )
                global_total_runs += 1

                if (run_id + 1) % 200 == 0:
                    current_sdc_rate = sdc_count_input / (run_id + 1) * 100
                    print(f"  进度: {run_id + 1}/{NUM_RUNS_PER_INPUT}, 当前输入SDC率: {current_sdc_rate:.2f}%")


    finally:
        # 确保在程序退出前关闭文件
        if hasattr(injector, "_csv_file") and injector._csv_file and not getattr(injector._csv_file, "closed", True):
            injector._csv_file.close()
            print(f"✅ CSV log file closed.")
        injector._remove_all_hooks()


    # 7. 汇总
    final_rate = (global_sdc_count / global_total_runs) * 100 if global_total_runs else 0
    print("\n====================================")
    print(f"所有测试完成。总运行次数: {global_total_runs}, 全局 SDC 计数: {global_sdc_count}, 全局 SDC 率: {final_rate:.2f}%")
    print(f"日志文件: '{global_log_path}'")
    
    # --- 8. 生成总结文件 (已根据模型信息修正) ---
    summary_path = os.path.join(LOGS_DIR, "pubmedbert_experiment_summary.txt")

    with open(summary_path, 'w') as f:
        f.write("PubMedBert Fault Injection Summary (All Injectable Layers/Stages)\n")
        f.write("============================================================\n")
        f.write(f"Total runs: {global_total_runs}\n")
        f.write(f"Global SDC count: {global_sdc_count}\n")
        f.write(f"Global SDC rate: {final_rate:.2f}%\n")
        f.write(f"Model Path: {MODEL_PATH}\n")
        f.write(f"Injection Mode: Single Bitflip per run (Full Random).\n")
        f.write(f"Target Selection: Randomly selected ONE module from {len(all_targets)} targets for EACH run.\n")

    print(f"✅ 总结文件已生成: '{summary_path}'")


if __name__ == "__main__":
    # ❌ 移除所有随机种子，确保全随机注入
    setup_and_run()