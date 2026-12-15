import torch
import os
import csv
import random
from collections import Counter
from transformers import T5Tokenizer
# 假设 FaultInjector 和 DecoderWithLMHead 在当前目录下或已正确导入
from fault_injector import FaultInjector
from export_t5_split import DecoderWithLMHead # 仅在需要实例化时才需要

# =========================
# 2. 配置区域
# =========================
ENCODER_PATH = "./t5_encoder.pt"
DECODER_PATH = "./t5_decoder.pt"
INPUTS_FILE = "./t5decoder_inputs.txt"
LOGS_DIR = "./t5_logs/"
NUM_RUNS_PER_INPUT = 1000  # 每个输入的注入次数
MAX_GEN_LENGTH = 50        # 定义最大生成的新 Token 数量
TARGET_COMPONENT = "decoder" # <-- **请在这里修改为您要测试的目标** ("encoder" 或 "decoder")
os.makedirs(LOGS_DIR, exist_ok=True)
if not os.path.isfile(INPUTS_FILE):
    raise FileNotFoundError(f"输入文件 '{INPUTS_FILE}' 不存在。")

with open(INPUTS_FILE, 'r', encoding='utf-8') as f:
    input_texts = [line.strip() for line in f if line.strip()]
print(f"✅ 加载 {len(input_texts)} 条输入样本。")

# -----------------------------
# 🆕 设备配置修改
# -----------------------------
# 自动选择设备：如果有 CUDA 可用则使用 GPU，否则使用 CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    MAP_LOCATION = "cuda"
    print("🚀 检测到 CUDA，将使用 GPU 运行。")
else:
    DEVICE = torch.device("cpu")
    MAP_LOCATION = "cpu"
    print("💻 未检测到 CUDA，将使用 CPU 运行。")
# -----------------------------


# =========================
# 3. 加载模型与 Tokenizer (使用本地文件)
# =========================
print("🔹 正在加载 T5 Tokenizer 和拆分模型 ...")
try:
    tokenizer = T5Tokenizer.from_pretrained("t5-base")
except Exception as e:
    print(f"⚠️ 警告：Tokenizer加载可能失败，请确保网络连接或使用本地路径：{e}")

try:
    # -----------------------------
    # 💻 修改模型加载的 map_location 参数，并移动到 DEVICE
    # -----------------------------
    # 加载并移动到选定的设备
    encoder = torch.load(ENCODER_PATH, map_location=MAP_LOCATION, weights_only=False)
    decoder_wrapper = torch.load(DECODER_PATH, map_location=MAP_LOCATION, weights_only=False)
    
    # 将模型移动到选定的设备并设置 eval 模式
    encoder.to(DEVICE).eval()

    # 确保加载的实例类型正确
    if hasattr(decoder_wrapper, 'decoder'):
        decoder_stack = decoder_wrapper.decoder
        print("✅ 模型加载成功 (DecoderWithLMHead)。")
    else:
        decoder_stack = decoder_wrapper
        print("✅ 模型加载成功 (T5Stack)。")

    decoder_wrapper.to(DEVICE).eval() # 整个包装器移到 DEVICE

except Exception as e:
    print(f"❌ 模型文件加载失败，请检查路径和文件完整性: {e}")
    exit()

# =========================
# 4. 定义可注入结构映射 (扩展包含 LayerNorm 和 Bias) - 保持不变
# =========================
if TARGET_COMPONENT == "encoder":
    model_for_injection = encoder # T5Stack (Encoder)
    STAGE_MAP = {
        # Attention Weights
        "layer.0.SelfAttention.q": "ENC_Q",
        "layer.0.SelfAttention.k": "ENC_K",
        "layer.0.SelfAttention.v": "ENC_V",
        "layer.0.SelfAttention.o": "ENC_O",
        
        # Relative Position Bias
        "layer.0.SelfAttention.relative_attention_bias": "ENC_REL_BIAS",

        # LayerNorms
        "layer.0.layer_norm": "ENC_ATTN_NORM",
        "layer.1.layer_norm": "ENC_FFN_NORM",
        
        # FFN Weights
        "layer.1.DenseReluDense.wi": "ENC_FFN_UP",
        "layer.1.DenseReluDense.wo": "ENC_FFN_DOWN"
    }
    CSV_PATH = os.path.join(LOGS_DIR, "t5_encoder_injection_log_full_seq.csv")
elif TARGET_COMPONENT == "decoder":
    model_for_injection = decoder_stack # T5Stack (Decoder)
    STAGE_MAP = {
        # Decoder Self-Attention Weights
        "layer.0.SelfAttention.q": "DEC_SELF_Q",
        "layer.0.SelfAttention.k": "DEC_SELF_K",
        "layer.0.SelfAttention.v": "DEC_SELF_V",
        "layer.0.SelfAttention.o": "DEC_SELF_O",
        "layer.0.SelfAttention.relative_attention_bias": "DEC_SELF_REL_BIAS",
        "layer.0.layer_norm": "DEC_SELF_NORM",

        # Cross-Attention Weights
        "layer.1.EncDecAttention.q": "DEC_CROSS_Q",
        "layer.1.EncDecAttention.k": "DEC_CROSS_K",
        "layer.1.EncDecAttention.v": "DEC_CROSS_V",
        "layer.1.EncDecAttention.o": "DEC_CROSS_O",
        "layer.1.layer_norm": "DEC_CROSS_NORM",

        # FFN Weights
        "layer.2.DenseReluDense.wi": "DEC_FFN_UP",
        "layer.2.DenseReluDense.wo": "DEC_FFN_DOWN",
        "layer.2.layer_norm": "DEC_FFN_NORM"
    }
    CSV_PATH = os.path.join(LOGS_DIR, "t5_decoder_injection_log_full_seq.csv")
else:
    raise ValueError(f"不支持的目标组件: {TARGET_COMPONENT}")
    
NUM_LAYERS = len(model_for_injection.block)

# =========================
# 5. 构造 FaultInjector (保持不变)
# =========================
injector = FaultInjector(
    model=model_for_injection, # 注入到拆分的组件上
    output_csv_path=CSV_PATH,
    inject_mode="single",
    inject_stages=set(STAGE_MAP.values())
)

# =========================
# 6. 收集可注入模块 (保持不变)
# =========================
all_injection_configs = []
print("🔹 搜索注入目标 ...")
for i in range(NUM_LAYERS):
    for sub_path, stage_name in STAGE_MAP.items():
        full_path = f"block.{i}.{sub_path}"
        try:
            model_for_injection.get_submodule(full_path)
            all_injection_configs.append({
                "path": full_path,
                "stage": stage_name,
                "layer_idx": i
            })
        except AttributeError:
            pass
print(f"✅ 准备了 {len(all_injection_configs)} 个注入点。")


# =========================
# 🌟 重构: 自回归解码函数 (用于生成完整的序列)
# -----------------------------
# 💻 确保在函数内创建的张量也移动到 DEVICE
# -----------------------------
def greedy_decode_from_encoder_output(
    tokenizer, encoder_hidden_states, decoder_wrapper, max_length: int
):
    """
    手动实现 T5 的自回归解码过程，从 Encoder 输出开始，使用贪婪解码。
    返回完整的生成文本。
    """
    device = encoder_hidden_states.device
    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id
    
    # T5的初始 input_ids 应该只包含一个起始标记（通常是 <pad> 或 0）
    # 🚨 input_ids 必须位于正确的设备上
    input_ids = torch.tensor([[pad_token_id]], device=device)

    generated_ids = []

    # 假设输入序列长度为 0
    # start_len = input_ids.shape[1] # 这一行似乎没有使用，可以保留或移除

    for step in range(max_length):
        
        # 1. 执行前向传播（使用干净的 decoder_wrapper）
        with torch.no_grad():
            # 如果 TARGET_COMPONENT="decoder"，Hook 在此处触发！
            logits = decoder_wrapper(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden_states
            )

        # 2. 确定下一个 Token：取当前序列中最后一个位置的预测
        next_token_logits = logits[0, -1, :]
        next_token_id = torch.argmax(next_token_logits).item()

        # 3. 检查结束条件
        if next_token_id == eos_token_id or next_token_id == pad_token_id:
            break

        generated_ids.append(next_token_id)

        # 4. 准备下一轮的输入 - 累积 Token
        # 🚨 next_token_tensor 必须位于正确的设备上
        next_token_tensor = torch.tensor([[next_token_id]], device=device)
        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

    # 解码为文本
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return output_text, generated_ids

# =========================
# 7. 实验主循环 (修复后以支持 Decoder 注入)
# -----------------------------
# 💻 确保输入张量移动到 DEVICE
# -----------------------------

global_sdc_count, global_total_runs = 0, 0
print(f"\n开始执行故障注入实验 (目标: {TARGET_COMPONENT}, 基准: 完整序列比较)...")

for input_id, input_text in enumerate(input_texts):
    print(f"\n--- Input {input_id}: {input_text[:30]}... ---")

    # 🚨 关键修改：将输入张量移动到选定的 DEVICE
    inputs = tokenizer(input_text, return_tensors="pt").to(DEVICE)

    # ----------------------------------------------------
    # 🌟 NEW: 7a. 获取基准 (Clean Run) 输出
    # ----------------------------------------------------
    injector.disable() # 确保没有 hook 处于激活状态
    orig_gen_text = "ERROR_CLEAN_RUN_FAIL"
    total_runs_for_input = 0 # 记录实际成功完成推理的次数

    try:
        with torch.no_grad():
            # 1. Clean Encoder run (无论目标是 Encoder 还是 Decoder，都需要干净的 Encoder 输出)
            encoder_output_clean = encoder(**inputs)
            enc_out_clean = encoder_output_clean.last_hidden_state
            
            # 2. Clean Decoder run (用于获取基准)
            orig_gen_text, _ = greedy_decode_from_encoder_output(
                tokenizer, 
                enc_out_clean, 
                decoder_wrapper, # 此时 Decoder 是干净的
                max_length=MAX_GEN_LENGTH
            )
        print(f"基准生成文本 (Clean Run): '{orig_gen_text}'")
    except Exception as e:
        print(f"❌ 基准运行失败: {e}")
        continue # 跳过当前输入

    # ----------------------------------------------------
    # 7b. 执行 N 次故障注入 (根据 TARGET_COMPONENT 分支执行)
    # ----------------------------------------------------
    sdc_count = 0

    for run_id in range(1, NUM_RUNS_PER_INPUT + 1):
        injector.reset_run_state()
        chosen = random.choice(all_injection_configs) 
        
        # 1. 注册 Hook 到目标模型上 (Encoder 或 Decoder)
        injector.disable()
        injector.set_injection_target(
            chosen["path"],
            stage=chosen["stage"],
            hook_type="forward",
            context_info={"layer_idx": chosen["layer_idx"]}
        )
        injector.enable()

        faulty_text = "ERROR_RUN_FAIL" 
        
        try:
            # 2. 执行前向传播，根据目标组件决定在哪里注入故障
            if TARGET_COMPONENT == "encoder":
                # **Encoder 注入：** # 故障在 Encoder 运行时触发，Encoder 输出被污染。
                # 🚨 inputs 已经位于 DEVICE 上
                encoder_output_faulty = encoder(**inputs)
                enc_out_faulty = encoder_output_faulty.last_hidden_state
                
                # 使用受污染的 Encoder 输出进行 CLEAN Decoder 解码 (Hook 在 Encoder 运行时触发)
                faulty_text, _ = greedy_decode_from_encoder_output(
                    tokenizer,
                    enc_out_faulty, # 污染的 Encoder 输出
                    decoder_wrapper, # 干净的 Decoder
                    max_length=MAX_GEN_LENGTH
                )

            elif TARGET_COMPONENT == "decoder":
                # **Decoder 注入：**
                # Encoder 运行干净，Decoder 运行受污染。
                
                # 1. Encoder 运行干净
                # 🚨 inputs 已经位于 DEVICE 上
                encoder_output_clean = encoder(**inputs)
                enc_out_clean = encoder_output_clean.last_hidden_state
                
                # 2. 使用干净的 Encoder 输出，进行 FAULTY DECODER 解码 (Hook 在此函数内部的 Decoder 运行时触发)
                faulty_text, _ = greedy_decode_from_encoder_output(
                    tokenizer,
                    enc_out_clean, # 干净的 Encoder 输出
                    decoder_wrapper, # 污染的 Decoder (Hook 在此函数内部触发)
                    max_length=MAX_GEN_LENGTH
                )

        except Exception as e:
            # 捕获任何前向传播或 Hook 触发过程中的错误
            faulty_text = f"ERROR_RUN_FAIL: {e.__class__.__name__}"
            pass

        injector.disable() # 运行结束后立即禁用 hook

        # 3. SDC 判定和日志记录 (逻辑保持不变)
        is_successful_run = not faulty_text.startswith("ERROR_RUN_FAIL")

        if is_successful_run:
            total_runs_for_input += 1
            global_total_runs += 1

            # SDC 核心判定逻辑：完整生成的文本不同于基准文本
            is_sdc = (faulty_text != orig_gen_text)
            
            if is_sdc:
                sdc_count += 1
                global_sdc_count += 1
            
            # 写入 CSV (这里 layer_idx 传入 -1，因为日志记录逻辑会优先使用 Hook 中存储的 layer_idx)
            injector.log_sdc_info(
                run_id,
                input_text,
                orig_gen_text, # Original/Correct Text (基准序列)
                faulty_text,   # Faulty Text (故障序列)
                int(is_sdc),
                chosen["layer_idx"] # 传入当前选中的层索引
            )
        else:
            # 对于运行失败，也记录下来，但不计入 SDC 率分母
            injector.log_sdc_info(
                run_id, 
                input_text, 
                orig_gen_text, 
                faulty_text, 
                0, # 记为 0 SDC，但记录错误信息
                chosen["layer_idx"]
            )


        if (run_id) % 200 == 0 and run_id > 0:
            current_sdc_rate = sdc_count / total_runs_for_input * 100 if total_runs_for_input > 0 else 0
            print(f"  进度: {run_id}/{NUM_RUNS_PER_INPUT}, 当前 SDC率: {current_sdc_rate:.2f}% (基于 {total_runs_for_input} 次成功运行)")


    sdc_rate = sdc_count / total_runs_for_input * 100 if total_runs_for_input > 0 else 0
    print(f"✅ 输入 {input_id} 完成，SDC: {sdc_count}/{total_runs_for_input} ({sdc_rate:.2f}%)")

# =========================
# 8. 汇总结果 (保持不变)
# =========================
global_sdc_rate = (global_sdc_count / global_total_runs) * 100 if global_total_runs else 0
summary_path = os.path.join(LOGS_DIR, f"t5_{TARGET_COMPONENT}_summary_full_seq.csv")

with open(summary_path, "w") as f:
    f.write(f"T5 {TARGET_COMPONENT.upper()} Fault Injection Summary (Full Sequence Comparison)\n")
    f.write("==========================================\n")
    f.write(f"Total successful runs: {global_total_runs}\n")
    f.write(f"Global SDC count: {global_sdc_count}\n")
    f.write(f"Global SDC rate: {global_sdc_rate:.2f}%\n")
    f.write(f"Injection Mode: Single Random Bitflip per run.\n")
    f.write("SDC Definition: Faulty Generated Sequence != Clean Generated Sequence.\n")


if injector._csv_file and not getattr(injector._csv_file, "closed", True):
    injector._csv_file.close()

print(f"\n✅ 实验完成，总成功运行 {global_total_runs} 次，SDC率 {global_sdc_rate:.2f}%")
print(f"结果已保存至: {summary_path}")