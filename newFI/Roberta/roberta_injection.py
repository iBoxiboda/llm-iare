#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import random
from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
from transformers import RobertaForSequenceClassification, AutoTokenizer

# --- 导入 FaultInjector ---
try:
    # 确保 fault_injector.py 文件在当前目录下
    from fault_injector import FaultInjector
except ImportError:
    print("错误: 无法导入 FaultInjector。请确保 'fault_injector.py' 文件与本文件在同一目录下。")
    exit()

# ------------------ 配置区 ------------------
MODEL_PATH = "./roberta_models"      # ✅ 本地模型目录
INPUTS_FILE = "./roberta_inputs.txt"  # 每行一句文本
LOGS_DIR = "./roberta_logs"
NUM_RUNS_PER_INPUT = 10000
# --------------------------------------------

# Transformer Block 内部的线性层阶段定义
INJECTABLE_MODULE_STAGES = {
    "attention.self.query": "ATTN_Q",
    "attention.self.key": "ATTN_K",
    "attention.self.value": "ATTN_V",
    "attention.output.dense": "ATTN_O",
    "intermediate.dense": "FFN_UP",
    "output.dense": "FFN_DOWN",
}

def get_all_injectable_targets(model: RobertaForSequenceClassification) -> List[Dict[str, Any]]:
    """
    遍历 RoBERTa 模型结构，获取所有可注入模块：包括 Embeddings, LayerNorms, Linear layers, 和 Classification Head。
    """
    targets = []
    
    # RoBERTa 的主体模块是 model.roberta
    if not hasattr(model, 'roberta') or not hasattr(model.roberta, 'encoder'):
        print("错误: 模型结构不符合预期的 RoBERTa/Encoder 格式。")
        return targets

    backbone = model.roberta
    encoder = backbone.encoder
    NUM_LAYERS = len(encoder.layer)

    # --- A. 注入 Embedding 层 (Layer ID = -1) ---
    EMB_LAYER_IDX = -1  
    
    if hasattr(backbone, "embeddings"):
        emb = backbone.embeddings
        
        # 1. Word Embeddings
        if hasattr(emb, "word_embeddings"):
            targets.append({"module": emb.word_embeddings, "stage": "EMB_WORD", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "roberta.embeddings.word_embeddings"})
        
        # 2. Position Embeddings
        if hasattr(emb, "position_embeddings"):
            targets.append({"module": emb.position_embeddings, "stage": "EMB_POS", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "roberta.embeddings.position_embeddings"})
        
        # 3. LayerNorm (RoBERTa的 Embedding LayerNorm)
        if hasattr(emb, "LayerNorm"):
            targets.append({"module": emb.LayerNorm, "stage": "LN_EMB", "layer_idx": EMB_LAYER_IDX, "hook_type": "forward", "sub_module_name": "roberta.embeddings.LayerNorm"})

    # --- B. 注入 Transformer Layer 内部的模块 ---
    for layer_idx, layer in enumerate(encoder.layer):
        # 1. 注入核心的线性层 (Q, K, V, O, F1, F2)
        layer_prefix = f"roberta.encoder.layer.{layer_idx}"
        for sub_module_name, stage in INJECTABLE_MODULE_STAGES.items():
            try:
                module = layer.get_submodule(sub_module_name)
                targets.append({
                    "module": module,
                    "stage": stage,
                    "layer_idx": layer_idx,
                    "hook_type": "forward",
                    "sub_module_name": f"{layer_prefix}.{sub_module_name}"  
                })
            except Exception:
                continue

        # 2. 注入 Block 内的 LayerNorms (ATTN_LN 和 FFN_LN)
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
                    "sub_module_name": f"{layer_prefix}.{name}"
                })

    # --- C. 注入 Classification Head (Layer ID = NUM_LAYERS) ---
    HEAD_LAYER_IDX = NUM_LAYERS  
    
    # RoBERTaForSequenceClassification 的分类头通常是 model.classifier
    if hasattr(model, "classifier"):
        # 尝试遍历 classifier 的子模块以捕获 dense, out_proj 等
        classifier_modules_found = False
        for name, module in model.classifier.named_modules():
            # 过滤掉顶层 classifier 模块本身，只捕获内部的 nn.Linear
            if isinstance(module, nn.Linear) and name:
                targets.append({
                    "module": module,  
                    "stage": "CLS_HEAD",  
                    "layer_idx": HEAD_LAYER_IDX,  
                    "hook_type": "forward",  
                    "sub_module_name": f"classifier.{name}"
                })
                classifier_modules_found = True
        
        # 如果 classifier 本身就是一个Module，且没有发现子模块（例如：只有一层 Linear）
        if not classifier_modules_found and isinstance(model.classifier, (nn.Linear, nn.Sequential)):
             targets.append({
                 "module": model.classifier,  
                 "stage": "CLS_HEAD",  
                 "layer_idx": HEAD_LAYER_IDX,  
                 "hook_type": "forward",  
                 "sub_module_name": "classifier"
             })
            
    return targets


def setup_and_run():
    # 1. 检查输入文件和创建目录
    print(f"检查输入文件: {INPUTS_FILE}")
    if not os.path.isfile(INPUTS_FILE):
        raise FileNotFoundError(f"输入文件 {INPUTS_FILE} 不存在，请每行放一条输入样本。")

    os.makedirs(LOGS_DIR, exist_ok=True)
    print(f"日志目录已创建或已存在: {LOGS_DIR}")

    # 2. 加载输入文本
    with open(INPUTS_FILE, 'r', encoding='utf-8') as f:
        input_texts = [line.strip() for line in f if line.strip()]
    if not input_texts:
        raise RuntimeError("输入文件为空。")
    print(f"已加载 {len(input_texts)} 个输入文本。")

    # 3. 加载本地 RoBERTa 模型和分词器
    print(f"\n加载本地模型和分词器: {MODEL_PATH} ...")
    try:
        # 使用 RobertaForSequenceClassification
        model: RobertaForSequenceClassification = RobertaForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
        # 优先从本地加载 tokenizer
        try:
             tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        except Exception:
             print("本地 tokenizer 不可用，使用 hub 的 roberta-base tokenizer...")
             tokenizer = AutoTokenizer.from_pretrained("roberta-base")
             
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
        print("错误: 未找到可注入的 RoBERTa 模块。")
        return
    print(f"找到 {len(all_targets)} 个可注入模块。")
    
    all_unique_stages = list(set(t['stage'] for t in all_targets))


    # 5. 初始化注入器
    global_log_path = os.path.join(LOGS_DIR, "roberta_injection_log.csv")
    injector = FaultInjector(
        model=model,
        output_csv_path=global_log_path,
        inject_mode="single",
        inject_stages=all_unique_stages
    )

    global_sdc_count = 0
    global_total_runs = 0

    # 6. 遍历输入执行故障注入
    print("\n开始故障注入测试 (全随机注入)...")
    
    # 确保清除所有钩子
    if hasattr(injector, "_remove_all_hooks"):
        injector._remove_all_hooks()  

    try:
        for input_id, input_text in enumerate(input_texts):
            print(f"\n--- Input {input_id}: '{input_text[:50]}...' ---")
            
            # 编码输入
            encoded_input = tokenizer.encode_plus(
                input_text,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=512
            )
            input_ids = encoded_input['input_ids'].to(device)
            attention_mask = encoded_input['attention_mask'].to(device)
            
            # 无故障推理 (基线)
            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                base_pred_id = torch.argmax(logits, dim=-1).item()
                # 安全地获取标签
                base_pred_token = model.config.id2label.get(base_pred_id, str(base_pred_id))
            print(f"原始预测: '{base_pred_token}' (ID={base_pred_id})")

            # 故障注入
            sdc_count_input = 0
            for run_id in range(NUM_RUNS_PER_INPUT):
                target = random.choice(all_targets)
                
                # 1. 动态设置 Hook
                if hasattr(injector, "_remove_all_hooks"): # 再次确保钩子清除
                    injector._remove_all_hooks()
                    
                injector.set_injection_target(
                    module_name_or_module=target["module"],
                    stage=target["stage"],
                    hook_type=target["hook_type"],
                    # 移除 module_path 传递
                    context_info={"layer_idx": target["layer_idx"]}  
                )

                injector.reset_run_state()
                injector.enable()

                try:
                    # 2. 注入推理
                    with torch.no_grad():
                        faulty_outputs = model(input_ids, attention_mask=attention_mask)
                        faulty_logits = faulty_outputs.logits
                        faulty_pred_id = torch.argmax(faulty_logits, dim=-1).item()
                        faulty_pred_token = model.config.id2label.get(faulty_pred_id, str(faulty_pred_id))
                except Exception as e:
                    # print(f"Run {run_id} 发生错误: {e}")
                    faulty_pred_id = -1
                    faulty_pred_token = "ERROR"
                    injector.disable()
                    continue # 跳过本次循环
                finally:
                    injector.disable() # 确保禁用

                # 3. 记录
                is_sdc = (base_pred_id != faulty_pred_id)
                if is_sdc:
                    global_sdc_count += 1
                    sdc_count_input += 1

                log_run_id = f"input_{input_id}_{run_id}"

                # 移除 module_path 参数
                injector.log_sdc_info(
                    run_id=log_run_id,
                    input_text=input_text,
                    original_next_token=base_pred_token,
                    faulty_next_token=faulty_pred_token,
                    is_sdc=is_sdc,
                    layer_idx=target["layer_idx"]
                )
                global_total_runs += 1

                if (run_id + 1) % 200 == 0:
                    current_sdc_rate = sdc_count_input / (run_id + 1) * 100
                    print(f"  进度: {run_id + 1}/{NUM_RUNS_PER_INPUT}, 当前输入SDC率: {current_sdc_rate:.2f}%")
            
            final_input_rate = (sdc_count_input / NUM_RUNS_PER_INPUT) * 100
            print(f"✅ 输入 {input_id} 测试完成，SDC: {sdc_count_input}/{NUM_RUNS_PER_INPUT} ({final_input_rate:.2f}%)")


    finally:
        # 确保在程序退出前关闭文件和清除钩子
        if hasattr(injector, "_csv_file") and injector._csv_file and not getattr(injector._csv_file, "closed", True):
            injector._csv_file.close()
            print(f"✅ CSV log file closed.")
        if hasattr(injector, "_remove_all_hooks"):
            injector._remove_all_hooks()


    # 7. 汇总
    final_rate = (global_sdc_count / global_total_runs) * 100 if global_total_runs else 0
    print("\n====================================")
    print(f"所有测试完成。总运行次数: {global_total_runs}, 全局 SDC 计数: {global_sdc_count}, 全局 SDC 率: {final_rate:.2f}%")
    print(f"日志文件: '{global_log_path}'")
    
    # --- 8. 生成总结文件 ---
    summary_path = os.path.join(LOGS_DIR, "roberta_experiment_summary.txt")

    with open(summary_path, 'w') as f:
        f.write("RoBERTa Fault Injection Summary (Dynamic Module Discovery)\n")
        f.write("========================================================\n")
        f.write(f"Total runs: {global_total_runs}\n")
        f.write(f"Global SDC count: {global_sdc_count}\n")
        f.write(f"Global SDC rate: {final_rate:.2f}%\n")
        f.write(f"Model Path: {MODEL_PATH}\n")
        f.write(f"Injection Mode: Single Bitflip per run (Full Random).\n")
        f.write(f"Target Selection: Dynamic discovery, selected ONE module from {len(all_targets)} targets for EACH run.\n")

    print(f"✅ 总结文件已生成: '{summary_path}'")


if __name__ == "__main__":
    setup_and_run()