import torch
import os
import csv
import random
from transformers import AutoModelForCausalLM, AutoTokenizer
from fault_injector import FaultInjector # 假设您已经提供了此类的实现
import torch.nn as nn

# --- 1. 配置 ---
# 使用 Qwen2.5-1.5B-Instruct 模型
MODEL_PATH = "Qwen/Qwen2.5-1.5B-Instruct" 
INPUTS_FILE = "./qwen_inputs.txt"
LOGS_DIR = "./qwen_logs/"
NUM_RUNS_PER_INPUT = 1000

if not os.path.isfile(INPUTS_FILE):
    raise FileNotFoundError(f"输入文件 '{INPUTS_FILE}' 不存在，请创建并每行放一个输入文本。")

os.makedirs(LOGS_DIR, exist_ok=True)

with open(INPUTS_FILE, 'r', encoding='utf-8') as f:
    input_texts = [line.strip() for line in f if line.strip()]
if not input_texts:
    raise ValueError(f"'{INPUTS_FILE}' 为空。")

print(f"✅ 加载 {len(input_texts)} 条输入样本。")

print(f"Loading {MODEL_PATH} ...")
try:
    # 加载模型和分词器
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, 
        torch_dtype=torch.float32, 
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    print("✅ 模型加载成功。")
except Exception as e:
    raise RuntimeError(f"模型加载失败: {e}")

# --- 2. 准备所有可能的注入目标 (基于 Qwen/Llama 结构) ---

# Transformer Block 内部的子模块路径后缀和对应的故障注入阶段名
STAGE_MAP = {
    # LayerNorms
    "input_layernorm": "LN_INPUT",         # LayerNorm before Attention
    "post_attention_layernorm": "LN_ATTN_OUT", # LayerNorm before MLP

    # Attention Projections
    "self_attn.q_proj": "ATTN_Q",
    "self_attn.k_proj": "ATTN_K",
    "self_attn.v_proj": "ATTN_V",
    "self_attn.o_proj": "ATTN_O",

    # MLP Projections
    "mlp.gate_proj": "FFN_GATE", 
    "mlp.up_proj": "FFN_UP", 
    "mlp.down_proj": "FFN_DOWN"
}

# 独立阶段名称
EMBEDDING_STAGE = {"model.embed_tokens": "EMB_TOKEN"}
LN_FINAL_STAGE = "LN_FINAL"

NUM_LAYERS = model.config.num_hidden_layers
GLOBAL_LOG_PATH = os.path.join(LOGS_DIR, "qwen1.5B_layer_specific_injection_log.csv")

# 收集所有阶段名称用于 FaultInjector 初始化
all_stages = set(STAGE_MAP.values()) | set(EMBEDDING_STAGE.values()) | {LN_FINAL_STAGE}

# 初始化 FaultInjector，移除 seed 参数
injector = FaultInjector(
    model=model,
    output_csv_path=GLOBAL_LOG_PATH,
    inject_mode="single",
    inject_stages=all_stages,
)

# 收集所有 (path, stage, layer_idx) 配置
all_injection_configs = []
print("Preparing exact injection targets (including LayerNorms and Embeddings)...")

# --- A. 注入 Embedding 层 ---
# 对于嵌入层，我们使用 layer_idx = -1 来表示它们在 Block 结构之外，且在输入端
EMB_LAYER_IDX = -1
for path, stage_name in EMBEDDING_STAGE.items():
    try:
        if isinstance(model.get_submodule(path), nn.Embedding):
            all_injection_configs.append({
                "path": path,
                "stage": stage_name,
                "layer_idx": EMB_LAYER_IDX,
                "hook_type": "forward" # 注入 Embedding 查找的结果 (输出张量)
            })
    except AttributeError:
        print(f"⚠️ 路径 {path} 不存在，跳过。")


# --- B. 注入 Block 内部的所有层 ---
for i in range(NUM_LAYERS):
    base_path = f"model.layers.{i}"
    
    for sub_path_suffix, stage_name in STAGE_MAP.items():
        full_path = f"{base_path}.{sub_path_suffix}"
        
        try:
            # 确认模块存在
            model.get_submodule(full_path)
            
            # 判断是否为 LayerNorm，LayerNorm需要特殊处理 (它通常是前馈)
            is_layernorm = "layernorm" in sub_path_suffix
            
            all_injection_configs.append({
                "path": full_path,
                "stage": stage_name,
                "layer_idx": i,
                # 注入该子模块的输出张量
                "hook_type": "forward" 
            })
        except AttributeError:
            # print(f"⚠️ 路径 {full_path} 不存在，跳过。")
            pass

# --- C. 注入最后的 LayerNorm (model.norm) ---
LN_F_PATH = "model.norm"
LN_FINAL_LAYER_IDX = NUM_LAYERS # 使用一个特殊的索引来表示最终层

try:
    if isinstance(model.get_submodule(LN_F_PATH), nn.LayerNorm):
        all_injection_configs.append({
            "path": LN_F_PATH,
            "stage": LN_FINAL_STAGE,
            "layer_idx": LN_FINAL_LAYER_IDX, 
            "hook_type": "forward"
        })
except AttributeError:
    print(f"⚠️ 路径 {LN_F_PATH} 不存在，跳过。")


print(f"✅ 准备了 {len(all_injection_configs)} 个精确的 (Layer, Stage) 注入配置。")

# --- 3. 故障注入测试 (核心循环) ---
print("\n开始执行故障注入实验...")
global_sdc_count = 0
global_total_runs = 0

for input_id, input_text in enumerate(input_texts):
    print(f"\n--- Input {input_id}: '{input_text}' ---")

    input_ids = tokenizer.encode(input_text, return_tensors='pt')

    # 基线推理：获取原始预测
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits[:, -1, :]
        orig_id = torch.argmax(logits, dim=-1).item()
        # skip_special_tokens=True 是一个好习惯，但对于 Qwen 可能需要调整
        orig_token = tokenizer.decode([orig_id], skip_special_tokens=True) 
    print(f"原始预测: {orig_token} (ID={orig_id})")

    sdc_count = 0
    # 核心：循环执行 NUM_RUNS_PER_INPUT 次，每次随机选择一个目标注入一次故障
    for run_id in range(NUM_RUNS_PER_INPUT):
        injector.reset_run_state()

        # 1. 随机选择注入点：从所有配置中随机选一个
        chosen_config = random.choice(all_injection_configs)

        # 2. 动态设置并启用 Hook
        injector.disable() # 确保移除上一次运行留下的任何 Hook
        injector.set_injection_target(
            module_name_or_module=chosen_config["path"],
            stage=chosen_config["stage"],
            hook_type=chosen_config.get("hook_type", "forward"), # 默认为 forward
            context_info={"layer_idx": chosen_config["layer_idx"]}
        )
        injector.enable() # 启用当前选中的 Hook

        # 3. 运行注入后的推理
        with torch.no_grad():
            try:
                outputs = model(input_ids)
                logits = outputs.logits[:, -1, :]
                faulty_id = torch.argmax(logits, dim=-1).item()
                faulty_token = tokenizer.decode([faulty_id], skip_special_tokens=True)
            except Exception as e:
                # 记录 CUDA 或其他运行时错误导致的崩溃
                print(f"运行时错误: {e}")
                faulty_id = -1
                faulty_token = "ERROR"

        # 4. 记录结果
        is_sdc = (orig_id != faulty_id)
        if is_sdc:
            sdc_count += 1
            global_sdc_count += 1

        # 记录 SDC 信息，仅保留 layer_idx
        # 注意: 移除了 'injection_path' 参数以解决 TypeError
        injector.log_sdc_info(run_id, input_text, orig_token, faulty_token, is_sdc,
                              layer_idx=chosen_config["layer_idx"]) 
        global_total_runs += 1

        if (run_id + 1) % 200 == 0:
            current_sdc_rate = sdc_count / (run_id + 1) * 100
            print(f"  进度: {run_id + 1}/{NUM_RUNS_PER_INPUT}, 当前 SDC率: {current_sdc_rate:.2f}%")

    # 禁用 Hook 以确保模型状态干净
    injector.disable()

    sdc_rate = (sdc_count / NUM_RUNS_PER_INPUT) * 100
    print(f"✅ 输入 {input_id} 测试完成，SDC: {sdc_count}/{NUM_RUNS_PER_INPUT} ({sdc_rate:.2f}%)")

# --- 4. 收尾 ---
global_sdc_rate = (global_sdc_count / global_total_runs) * 100 if global_total_runs else 0
summary_path = os.path.join(LOGS_DIR, "qwen1.5B_experiment_summary.txt")

with open(summary_path, 'w') as f:
    f.write("Qwen2.5-1.5B-Instruct Fault Injection Summary (Layer-Specific Test)\n")
    f.write("=============================================\n")
    f.write(f"Total runs: {global_total_runs}\n")
    f.write(f"Global SDC count: {global_sdc_count}\n")
    f.write(f"Global SDC rate: {global_sdc_rate:.2f}%\n")
    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Injection Mode: Single Bitflip per run.\n")
    f.write(f"Target Selection: Randomly selected ONE (Layer, Stage) pair for EACH run.\n")
    f.write(f"Randomness: No fixed seed used.\n")


if injector._csv_file and not getattr(injector._csv_file, "closed", True):
    injector._csv_file.close()

print(f"\n✅ 实验完成，共 {global_total_runs} 次运行，SDC率 {global_sdc_rate:.2f}%")
print(f"结果已保存至: {summary_path} 和 {GLOBAL_LOG_PATH}")