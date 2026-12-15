import torch
import os
import random
from typing import Dict, Any, List, Optional
import torch.nn as nn 

# 导入 FaultInjector
try:
    # 假设 fault_injector.py 提供了 FaultInjector 类
    from fault_injector import FaultInjector
except ImportError:
    print("错误: 无法导入 FaultInjector。请确保 'fault_injector.py' 文件与本文件在同一目录下。")
    exit()

# 尝试导入 transformers 组件，CodeBERT 通常基于 Roberta
try:
    from transformers import AutoModelForMaskedLM, AutoTokenizer, RobertaForMaskedLM
except ImportError:
    print("错误: 请安装 transformers 库 ('pip install transformers')。")
    exit()

# --- 配置 ---
MODEL_PATH = "./codebert_models"  # ✅ 本地模型路径（存放 microsoft/codebert-base-mlm）
INPUTS_FILE = "./codebert_inputs.txt"
LOGS_DIR = "./codebert_logs/"
NUM_RUNS_PER_INPUT = 1000

# CodeBERT（Roberta/BERT结构）的核心线性层阶段定义
INJECTABLE_MODULE_STAGES = {
    "attention.self.query": "Q",
    "attention.self.key": "K",
    "attention.self.value": "V",
    "attention.output.dense": "O",
    "intermediate.dense": "F1",
    "output.dense": "F2",
}


def get_all_injectable_targets(model: RobertaForMaskedLM) -> List[Dict[str, Any]]:
    """
    遍历模型结构，获取所有可注入模块（包括所有 LayerNorms、Embeddings 和 Head）。
    """
    targets = []
    encoder: Optional[nn.Module] = None

    # 尝试识别 CodeBERT 的 backbone (roberta 或 bert)
    if hasattr(model, "roberta") and hasattr(model.roberta, "encoder"):
        backbone = model.roberta
        encoder = model.roberta.encoder
    elif hasattr(model, "bert") and hasattr(model.bert, "encoder"):
        backbone = model.bert
        encoder = model.bert.encoder
    else:
        print("错误: 模型结构不符合预期（未找到 roberta.encoder 或 bert.encoder）")
        return targets

    # --- A. 注入 Embedding 层 (Layer ID = -1) ---
    EMB_LAYER_IDX = -1  
    
    # 词嵌入
    if hasattr(backbone.embeddings, "word_embeddings"):
        targets.append({
            "module": backbone.embeddings.word_embeddings,
            "stage": "EMB_WORD",
            "layer_idx": EMB_LAYER_IDX,
            "sub_module_name": "embeddings.word_embeddings",
            "hook_type": "forward"
        })
    # 位置嵌入
    if hasattr(backbone.embeddings, "position_embeddings"):
        targets.append({
            "module": backbone.embeddings.position_embeddings,
            "stage": "EMB_POS",
            "layer_idx": EMB_LAYER_IDX,
            "sub_module_name": "embeddings.position_embeddings",
            "hook_type": "forward"
        })
    # Token Type 嵌入 (RoBERTa 默认为0，但模块存在)
    if hasattr(backbone.embeddings, "token_type_embeddings"):
        targets.append({
            "module": backbone.embeddings.token_type_embeddings,
            "stage": "EMB_TYPE",
            "layer_idx": EMB_LAYER_IDX,
            "sub_module_name": "embeddings.token_type_embeddings",
            "hook_type": "forward"
        })
    # 初始 LayerNorm (紧随 Embedding 之后)
    if hasattr(backbone.embeddings, "LayerNorm"):
        targets.append({
            "module": backbone.embeddings.LayerNorm,
            "stage": "LN_EMB",
            "layer_idx": EMB_LAYER_IDX, 
            "sub_module_name": "embeddings.LayerNorm",
            "hook_type": "forward"
        })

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
                    "sub_module_name": f"layer.{layer_idx}.{sub_module_name}",
                    "hook_type": "forward"
                })
            except Exception:
                continue

        # 2. 注入 Block 内的 LayerNorms
        for name, module in layer.named_modules():
            if isinstance(module, nn.LayerNorm):
                if name.endswith("attention.output.LayerNorm"):
                    # Attention 之后的 LayerNorm
                    stage = "ATTN_LN"  
                elif name.endswith("output.LayerNorm"):
                    # FFN 之后的 LayerNorm
                    stage = "FFN_LN"  
                else:
                    continue
            
                # 确保 LayerNorm 不被重复添加 (根据 module 对象身份判断)
                if not any(t['module'] is module for t in targets):
                    targets.append({
                        "module": module,
                        "stage": stage,
                        "layer_idx": layer_idx,
                        "sub_module_name": f"layer.{layer_idx}.{name}",
                        "hook_type": "forward" 
                    })
    
    # --- C. 注入 MLM Head 的 Linear 层 (最终预测层) ---
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        targets.append({
            "module": model.lm_head,
            "stage": "MLM_HEAD",
            "layer_idx": len(encoder.layer), # 视为最后一个 Block 之后
            "sub_module_name": "lm_head",
            "hook_type": "forward" 
        })
        
    return targets


def setup_and_run():
    # 1. 检查输入文件和创建目录
    print(f"ℹ️ 检查输入文件: {INPUTS_FILE}")
    if not os.path.isfile(INPUTS_FILE):
        print(f"⚠️ 未找到 '{INPUTS_FILE}'，自动创建示例文件。")
        with open(INPUTS_FILE, 'w', encoding='utf-8') as f:
            f.write("def add(a, b): return a [MASK] b\n")
            f.write("if <mask> == '__main__': print('hello world')\n")

    os.makedirs(LOGS_DIR, exist_ok=True)
    print(f"📂 日志目录: {LOGS_DIR}")

    # 2. 读取输入
    with open(INPUTS_FILE, 'r', encoding='utf-8') as f:
        input_texts = [line.strip() for line in f if line.strip()]
    print(f"✅ 加载 {len(input_texts)} 条输入。")

    # 3. 加载 CodeBERT 模型
    print(f"\n加载模型和分词器: {MODEL_PATH} ...")
    try:
        # 确保使用 Auto 自动检测模型类型
        model: RobertaForMaskedLM = AutoModelForMaskedLM.from_pretrained(MODEL_PATH, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print(f"✅ 模型成功加载自 '{MODEL_PATH}'，运行在 {device} 上。")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print("请确保模型文件已下载到 './codebert_models' 目录下，或更改 MODEL_PATH。")
        return

    # 4. 获取注入模块
    all_targets = get_all_injectable_targets(model)
    if not all_targets:
        print("❌ 错误: 未找到可注入模块。请检查模型结构是否正确。")
        return
    print(f"✅ 找到 {len(all_targets)} 个可注入模块。")
    all_unique_stages = list(set(t['stage'] for t in all_targets))
    print(f"唯一注入阶段: {all_unique_stages}")

    # 5. 初始化注入器
    global_log_path = os.path.join(LOGS_DIR, "codebert_injection_log.csv")
    injector = FaultInjector(
        model=model,
        output_csv_path=global_log_path,
        inject_mode="single",
        inject_stages=all_unique_stages
    )

    global_sdc_count = 0
    global_total_runs = 0

    # 6. 故障注入测试
    print("\n--- 开始 CodeBERT 故障注入测试 (全随机注入) ---")
    
    # 确保在开始之前清除所有钩子
    injector._remove_all_hooks() 
    
    try:
        for input_text in input_texts:
            # 兼容 [MASK] 和 <mask> 的检查
            if "[MASK]" not in input_text and tokenizer.mask_token not in input_text:
                print(f"ℹ️ 跳过无 MASK 输入: {input_text[:40]}...")
                continue

            print(f"\n--- 测试输入 (Idx {input_texts.index(input_text)}): '{input_text[:60]}...' ---")
            
            # --- 标准化 MASK 标记 ---
            text_to_encode = input_text.replace("[MASK]", tokenizer.mask_token)
            
            encoded = tokenizer.encode_plus(
                text_to_encode,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=256
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            try:
                # 查找 mask token 的索引 (假设只有一个 MASK 或只取第一个)
                masked_indices = torch.where(input_ids == tokenizer.mask_token_id)
                if masked_indices[1].numel() == 0:
                     print(f"⚠️ 无法找到 mask token ({tokenizer.mask_token})，跳过输入: {input_text}")
                     continue
                # 仅使用第一个找到的 MASK 索引进行预测
                masked_index = masked_indices[1][0].item() 
            except Exception:
                print(f"⚠️ 输入 {input_text} 的 MASK 处理异常，跳过。")
                continue

            # --- 无注入推理 (基线) ---
            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask)
                base_logits = outputs.logits[0, masked_index, :]
                base_pred_id = torch.argmax(base_logits).item()
                base_pred_token = tokenizer.decode([base_pred_id], skip_special_tokens=True)

            print(f"  基线预测: '{base_pred_token}' (ID: {base_pred_id})")

            # --- 故障注入循环 ---
            sdc_count_input = 0
            for run_id in range(NUM_RUNS_PER_INPUT):
                # 随机选择一个注入目标
                target = random.choice(all_targets)
                
                # 1. 动态设置 Hook (每次循环前清除旧钩子，设置新钩子)
                injector._remove_all_hooks()
                injector.set_injection_target(
                    module_name_or_module=target["module"],
                    stage=target["stage"],
                    hook_type=target["hook_type"],
                    context_info={"layer_idx": target["layer_idx"]}
                )
                injector.reset_run_state()
                injector.enable() # 启用钩子

                faulty_pred_id = -1
                faulty_pred_token = "ERROR"
                is_sdc = False
                
                try:
                    # 2. 注入推理
                    with torch.no_grad():
                        faulty_outputs = model(input_ids, attention_mask=attention_mask)
                        faulty_logits = faulty_outputs.logits[0, masked_index, :]
                        faulty_pred_id = torch.argmax(faulty_logits).item()
                        faulty_pred_token = tokenizer.decode([faulty_pred_id], skip_special_tokens=True)
                        
                        # 3. 记录和计数
                        is_sdc = (base_pred_id != faulty_pred_id)
                        if is_sdc:
                            global_sdc_count += 1
                            sdc_count_input += 1
                            
                        # 使用一个更唯一的 run_id 格式
                        log_run_id = f"input_{input_texts.index(input_text)}_{run_id}"

                        # 修复点 1: 移除 log_sdc_info 中不存在的参数 (如 sub_module_name)
                        injector.log_sdc_info(
                            run_id=log_run_id,
                            input_text=input_text,
                            original_next_token=base_pred_token,
                            faulty_next_token=faulty_pred_token,
                            is_sdc=is_sdc,
                            layer_idx=target["layer_idx"],
                        )
                        global_total_runs += 1
                        
                except Exception as e:
                    print(f"  Run {run_id} 推理/记录错误: {e}")
                    faulty_pred_token = "INJECTION_ERROR"
                    
                finally:
                    injector.disable() # 运行结束后禁用钩子

                # 进度报告
                if (run_id + 1) % 200 == 0:
                    current_sdc_rate = sdc_count_input / (run_id + 1) * 100
                    print(f"  进度: {run_id + 1}/{NUM_RUNS_PER_INPUT}, 当前输入SDC率: {current_sdc_rate:.2f}%")
            
            print(f"  输入测试结束。该输入总共运行 {NUM_RUNS_PER_INPUT} 次, SDC {sdc_count_input} 次。")


    finally:
        # 修复点 2: 替换 injector.close() 为手动关闭内部文件流的逻辑
        if hasattr(injector, "_csv_file") and injector._csv_file and not getattr(injector._csv_file, "closed", True):
            injector._csv_file.close()
            print(f"\n✅ CSV log file manually closed.")
        injector._remove_all_hooks()
        print("✅ 所有模型钩子已移除。")

    # 7. 汇总结果
    final_rate = (global_sdc_count / global_total_runs) * 100 if global_total_runs else 0
    print("\n====================================")
    print("✨ 所有测试完成 ✨")
    print(f"总运行次数: {global_total_runs}")
    print(f"全局 SDC 次数: {global_sdc_count}")
    print(f"**全局 SDC 率: {final_rate:.2f}%**")
    print(f"详细日志文件: '{global_log_path}'")

    # --- 8. 生成总结文件 (已根据模型信息修正) ---
    summary_path = os.path.join(LOGS_DIR, "CodeBert_experiment_summary.txt")

    with open(summary_path, 'w') as f:
        f.write("CodeBert Fault Injection Summary (All Injectable Layers/Stages)\n")
        f.write("============================================================\n")
        f.write(f"Total runs: {global_total_runs}\n")
        f.write(f"Global SDC count: {global_sdc_count}\n")
        f.write(f"Global SDC rate: {final_rate:.2f}%\n")
        f.write(f"Model Path: {MODEL_PATH}\n")
        f.write(f"Injection Mode: Single Bitflip per run (Full Random).\n")
        f.write(f"Target Selection: Randomly selected ONE module from {len(all_targets)} targets for EACH run.\n")

    print(f"✅ 总结文件已生成: '{summary_path}'")


if __name__ == "__main__":
    # 移除随机种子，实现全随机注入
    setup_and_run()