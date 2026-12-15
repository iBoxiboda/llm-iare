from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import math
from typing import Callable, Dict, List, Optional, Tuple, Union
import os
import time

@dataclass
class ModelConfig:
    """LLM通用结构建模配置"""
    model_type: str = "Roberta"
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_key_value_heads: Optional[int] = None  # 新增: 用于Grouped Query Attention (GQA)
    intermediate_size: int = 3072
    max_seq_len: int = 512
    vocab_size: int = 50265
    position_embedding_size: int = 514
    has_adapters: bool = False
    adapter_positions: list = field(default_factory=list)
    is_decoder: bool = False
    has_cross_attention: bool = False
    use_relative_position: bool = False
    rotary_embedding: bool = False
    use_rms_norm: bool = False
    adapter_size: int = 64
    head_type: str = "lm"
    num_labels: int = 2
    attention_variant: str = "default"
    # 修正: 允许使用 SwiGLU/SiLU 激活函数名称，但仍使用 GELU 的 FLOPs 估算
    activation_function: str = "gelu"

    def __post_init__(self):
        """配置验证"""
        # 如果未指定 KV 头数，默认为 MHA (KV 头数 = Q 头数)
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_heads

        if self.hidden_size % self.num_heads != 0:
            raise ValueError(f"hidden_size({self.hidden_size})必须能被num_heads({self.num_heads})整除")
        if self.hidden_size % self.num_key_value_heads != 0:
            print(f"警告：hidden_size({self.hidden_size})未被num_key_value_heads({self.num_key_value_heads})整除，这在某些架构中是正常的（如GQA），但需要注意。")

        if self.has_adapters and not self.adapter_positions:
            print(f"警告：未指定adapter_positions，默认在所有层({self.num_layers}层)添加adapter")
            self.adapter_positions = list(range(1, self.num_layers + 1))
        if self.has_cross_attention and not self.is_decoder:
            print("警告：cross attention通常只在decoder中使用，但配置显示当前模型不是decoder")
        if self.attention_variant not in ["default", "flash", "sparse"]:
            raise ValueError(f"attention_variant {self.attention_variant} not supported. Supported: 'default', 'flash', 'sparse'")
        # 修正: 支持 SwiGLU/SiLU 激活函数
        supported_activations = ["relu", "gelu", "sigmoid", "silu", "swiglu"]
        if self.activation_function not in supported_activations:
            raise ValueError(f"activation_function {self.activation_function} not supported. Supported: {', '.join(supported_activations)}")

        # 6. 添加Qwen特定的验证 (新增)
        if self.model_type.lower().startswith("qwen"):
            if not self.is_decoder:
                print("警告: Qwen模型应该是decoder-only架构")
            if not self.rotary_embedding:
                print("警告: Qwen模型应该使用旋转位置编码")
            if not self.use_rms_norm:
                print("警告: Qwen模型应该使用RMSNorm")
            if self.activation_function not in ["swiglu", "silu"]:
                print(f"警告: Qwen通常使用SwiGLU/SiLU，当前配置: {self.activation_function}")
            
            if self.num_key_value_heads and self.num_heads % self.num_key_value_heads != 0:
                print(f"警告: Q头数({self.num_heads})应该能被KV头数({self.num_key_value_heads})整除")


class PreciseLayerAnalyzer:
    """精确到操作类型的逐层分析器"""

    def __init__(self, config: ModelConfig):
        """初始化分析器"""
        self.config = config
        self.operations = []
        self._validate_config()
        self.actual_token_length: Optional[int] = None
        self.batch_size: Optional[int] = None

    def _validate_config(self):
        """验证配置参数合理性"""
        pass # Validation is handled by ModelConfig.__post_init__

    def _get_seq_len(self):
        """获取有效序列长度"""
        if self.actual_token_length is not None:
            return min(self.actual_token_length, self.config.max_seq_len)
        else:
            return self.config.max_seq_len

    def _get_batch_size(self):
        """获取 batch size"""
        if self.batch_size is not None:
            return self.batch_size
        else:
            return 1

    def _record_ops(self, layer_type: str, layer_num: int, component: str, ops: dict):
        """记录原子操作计数"""
        operation_template = {
            "add": 0, "sub": 0, "mul": 0, "div": 0,
            "exp": 0, "softmax": 0,
            "rope": 0,
            "relu": 0, "sigmoid": 0,
        }
        # 筛选只保留模板中包含的操作
        valid_ops = {k: v for k, v in ops.items() if k in operation_template}
        operation_template.update(valid_ops)

        self.operations.append({
            "ModelType": self.config.model_type,
            "LayerType": layer_type,
            "LayerNum": layer_num,
            "Component": component,
            "hidden_size": self.config.hidden_size,
            "token": self._get_seq_len(),
            "batch_size": self._get_batch_size(),
            **operation_template
        })

    def _analyze_attention(self, layer_num: int, is_cross: bool):
        d_model = self.config.hidden_size
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()

        # QKV 头数
        q_heads = self.config.num_heads
        kv_heads = self.config.num_key_value_heads

        # 每个头的维度 (基于 Q 头计算)
        d_k = d_model // q_heads
        
        # K/V 投影后的总维度 (GQA/MQA)
        d_kv_proj = kv_heads * d_k

        layer_type = "Decoder" if self.config.is_decoder else "Encoder"

        # --- QKV 线性投影 (考虑 GQA/MQA) ---
        
        # 1. Q Projection (d_model -> d_model)
        q_mul = d_model * d_model * seq_len * batch_size
        q_add = (d_model - 1) * d_model * seq_len * batch_size
        
        # 2. K and V Projection (d_model -> d_kv_proj). K and V are separate projections.
        # 注意：K 和 V 的投影矩阵维度相同，但它们是两个独立的投影
        kv_mul = d_model * d_kv_proj * seq_len * batch_size
        kv_add = (d_model - 1) * d_kv_proj * seq_len * batch_size

        total_proj_mul = q_mul + 2 * kv_mul # Q + K + V
        total_proj_add = q_add + 2 * kv_add

        self._record_ops(layer_type, layer_num, "QKV_Linear", {
            "mul": total_proj_mul,
            "add": total_proj_add,
        })

        # 旋转位置编码 (如果使用)
        if self.config.rotary_embedding:
            self._analyze_rotary_embedding(layer_num, seq_len, d_k, batch_size)

        src_len = seq_len
        # --- 注意力核心计算 ---
        
        # QK^T: H_q * (S * S * d_k)
        if self.config.attention_variant == "default":
            qk_mul_add = q_heads * seq_len * src_len * d_k * batch_size
            scaling_div = q_heads * seq_len * src_len * batch_size
            softmax_ops = q_heads * seq_len * src_len * batch_size
            # Attn * V: H_q * (S * d_k * src_len)
            attn_v_mul_add = q_heads * seq_len * d_k * src_len * batch_size
            core_ops = {"mul": qk_mul_add + attn_v_mul_add, "add": qk_mul_add + attn_v_mul_add, "div": scaling_div, "softmax": softmax_ops}
        # ... (其他 attention_variant 保持不变)
        elif self.config.attention_variant == "flash":
            # 闪电注意力 (操作数量与标准注意力类似，但内存访问更优)
            qk_mul_add = q_heads * seq_len * src_len * d_k * batch_size
            scaling_div = q_heads * seq_len * src_len * batch_size
            softmax_ops = q_heads * seq_len * src_len * batch_size
            attn_v_mul_add = q_heads * seq_len * d_k * src_len * batch_size
            core_ops = {"mul": qk_mul_add + attn_v_mul_add, "add": qk_mul_add + attn_v_mul_add, "div": scaling_div, "softmax": softmax_ops}
        elif self.config.attention_variant == "sparse":
            # 稀疏注意力：假设窗口大小 k
            k = min(64, src_len)
            qk_mul_add = q_heads * seq_len * k * d_k * batch_size
            scaling_div = q_heads * seq_len * k * batch_size
            softmax_ops = q_heads * seq_len * k * batch_size
            attn_v_mul_add = q_heads * seq_len * d_k * k * batch_size
            core_ops = {"mul": qk_mul_add + attn_v_mul_add, "add": qk_mul_add + attn_v_mul_add, "div": scaling_div, "softmax": softmax_ops}
        else:
            core_ops = {}

        self._record_ops(layer_type, layer_num, "CrossAttention" if is_cross else "SelfAttention", core_ops)

        # 输出线性投影 (Output Projection) - d_model -> d_model
        self._record_ops(layer_type, layer_num, "O_Linear", {
            "mul": d_model * d_model * seq_len * batch_size,
            "add": (d_model - 1) * d_model * seq_len * batch_size,
        })

    def _analyze_ffn(self, layer_num: int):
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        d_model = self.config.hidden_size
        d_ffn = self.config.intermediate_size
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()

        # --- Qwen/LLaMA SwiGLU 修正: 两个向上投影 (Gate 和 Up) ---
        num_up_projections = 1
        component_name = "FFN_Up"

        # 检查是否为 SwiGLU/SiLU 风格的架构 (Qwen, LLaMA, Mistral, Gemma 等)
        # Qwen 模型的 activation_function 被设置为 'gelu' (作为近似) 或 'swiglu'/'silu'
        if self.config.model_type.lower().startswith("qwen") or self.config.activation_function in ["silu", "swiglu"]:
            num_up_projections = 2
            component_name = "FFN_Gate_Up"
        
        # FFN 向上投影 (d_model -> d_ffn) * num_up_projections
        up_mul = d_model * d_ffn * seq_len * batch_size * num_up_projections
        up_add = (d_model - 1) * d_ffn * seq_len * batch_size * num_up_projections

        # **修改点：将 Up/Gate 投影拆分记录** (针对 SwiGLU 精确计算)
        if num_up_projections == 2 and self.config.activation_function == "swiglu":
            # 1. Gate Projection (d_model -> d_ffn)
            self._record_ops(layer_type, layer_num, "FFN_Gate", {
                "mul": d_model * d_ffn * seq_len * batch_size,
                "add": (d_model - 1) * d_ffn * seq_len * batch_size,
            })
            # 2. Up Projection (d_model -> d_ffn)
            self._record_ops(layer_type, layer_num, "FFN_Up", {
                "mul": d_model * d_ffn * seq_len * batch_size,
                "add": (d_model - 1) * d_ffn * seq_len * batch_size,
            })
        else:
            # 原始的单投影记录（用于 GELU 或其他激活，或 SiLU/SwiGLU 的非标准表示）
            self._record_ops(layer_type, layer_num, component_name, {
                "mul": up_mul,
                "add": up_add,
            })
        
        # 激活函数
        activation_input_size = d_ffn * seq_len * batch_size
        
        # **修改点：针对 SwiGLU/SiLU 精确分析**
        if self.config.activation_function == "swiglu":
            # 假设结构是 Gate(x) * SiLU(Up(x))
            # 1. SiLU 激活（应用于 Up 投影的结果）
            self._analyze_silu(layer_num, activation_input_size, component_prefix="FFN_")
            # 2. 元素乘法（Gate 结果与 SiLU 结果相乘）
            self._record_ops(layer_type, layer_num, "SwiGLU_Elementwise_Mul", {"mul": activation_input_size})
            
        elif self.config.activation_function == "silu":
            # SiLU 激活
            self._analyze_silu(layer_num, activation_input_size, component_prefix="FFN_")

        elif self.config.activation_function == "relu":
            self._record_ops(layer_type, layer_num, "FFN_Activation", {"relu": activation_input_size})
            
        elif self.config.activation_function in ["gelu"]:
            # 这里的 GELU 估算用于近似标准 GELU
            self._analyze_gelu(layer_num, activation_input_size)
            
        elif self.config.activation_function == "sigmoid":
            self._record_ops(layer_type, layer_num, "FFN_Activation", {"sigmoid": activation_input_size})


        # FFN 向下投影 (d_ffn -> d_model)
        self._record_ops(layer_type, layer_num, "FFN_Down", {
            "mul": d_ffn * d_model * seq_len * batch_size,
            "add": (d_ffn - 1) * d_model * seq_len * batch_size,
        })

    def _analyze_layernorm(self, layer_num: int, position="pre"):
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()
        size = self.config.hidden_size * seq_len * batch_size

        # LayerNorm 或 RMSNorm 操作估算
        if self.config.use_rms_norm:
            # RMSNorm (Qwen 使用的): 2 乘 (平方/缩放)，1 加 (求和)，1 除 (开方)
            # 简化估算：1 mul for scaling, 1 mul for x^2, 1 add, 1 div
            ops = {"mul": 2 * size, "add": size, "div": size}
        else:
            # LayerNorm: Mean, Variance, Sub, Div (Normalization), Add, Mul (Scale/Shift)
            ops = {"add": 2 * size, "sub": size, "mul": 2 * size, "div": size}

        self._record_ops(layer_type, layer_num, f"Norm_{position}", ops)

    def _analyze_adapter(self, layer_num: int):
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        if self.config.has_adapters and layer_num in self.config.adapter_positions:
            adapter_size = self.config.adapter_size
            d_model = self.config.hidden_size
            seq_len = self._get_seq_len()
            batch_size = self._get_batch_size()

            # Adapter Down 投影 (d_model -> adapter_size)
            self._record_ops(layer_type, layer_num, "Adapter_Down", {
                "mul": d_model * adapter_size * seq_len * batch_size,
                "add": (d_model - 1) * adapter_size * seq_len * batch_size,
            })

            # Adapter 激活函数 (使用 FFN 相同的逻辑)
            activation_size = adapter_size * seq_len * batch_size
            if self.config.activation_function == "relu":
                self._record_ops(layer_type, layer_num, "Adapter_Activation", {"relu": activation_size})
            elif self.config.activation_function in ["gelu", "silu", "swiglu"]:
                # 注意：这里为了兼容性，沿用了原先的 GELU 估算，但推荐使用 _analyze_silu/gelu
                self._analyze_gelu(layer_num, activation_size, component_prefix="Adapter_")
            elif self.config.activation_function == "sigmoid":
                self._record_ops(layer_type, layer_num, "Adapter_Activation", {"sigmoid": activation_size})

            # Adapter Up 投影 (adapter_size -> d_model)
            self._record_ops(layer_type, layer_num, "Adapter_Up", {
                "mul": adapter_size * d_model * seq_len * batch_size,
                "add": (adapter_size - 1) * d_model * seq_len * batch_size,
            })

            # Adapter 残差连接
            self._record_ops(layer_type, layer_num, "Adapter_Residual", {
                "add": d_model * seq_len * batch_size
            })

    def _analyze_relative_position(self, layer_num: int):
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        heads = self.config.num_heads
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()

        # 相对位置偏置添加到 Attention Logits
        self._record_ops(layer_type, layer_num, "RelativePositionBias", {
            "add": heads * seq_len * seq_len * batch_size,
        })

    def _analyze_rotary_embedding(self, layer_num: int, seq_len: int, d_k: int, batch_size: int):
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        heads = self.config.num_heads
        # RoPE 涉及旋转矩阵乘法，近似为 2 次乘法和 2 次加法
        
        # 旋转 Q 向量
        q_mul_ops = heads * seq_len * d_k * 2 * batch_size
        q_add_ops = heads * seq_len * d_k * 2 * batch_size
        
        # 旋转 K 向量 (使用 KV 头数)
        kv_heads = self.config.num_key_value_heads
        k_mul_ops = kv_heads * seq_len * d_k * 2 * batch_size
        k_add_ops = kv_heads * seq_len * d_k * 2 * batch_size

        total_mul = q_mul_ops + k_mul_ops
        total_add = q_add_ops + k_add_ops

        self._record_ops(layer_type, layer_num, "RotaryEmbedding", {
             "mul": total_mul,
             "add": total_add,
             "rope": total_mul + total_add # 使用自定义 'rope' 字段标记
             })

    def _analyze_embedding(self):
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()
        d_model = self.config.hidden_size

        # Token Embedding (查找表操作，算术操作很少，主要看作内存访问)
        self._record_ops("Embedding", 0, "TokenEmbedding", {
             "mul": 0,
             "add": 0
             })

        # 位置编码 (如果使用绝对位置编码，如 BERT/RoBERTa)
        if not self.config.use_relative_position and not self.config.rotary_embedding:
            self._record_ops("Embedding", 0, "PositionEmbedding", {
                "add": d_model * seq_len * batch_size,
                })

        # 类型编码 (例如 BERT 的 Segment Embedding)
        if self.config.model_type in ["BERT", "RoBERTa", "PubMedBert"]:
            self._record_ops("Embedding", 0, "TypeEmbedding", {
                "add": d_model * seq_len * batch_size,
                })

    def _analyze_output_head(self):
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()
        d_model = self.config.hidden_size
        head_layer_num = self.config.num_layers + 1

        if self.config.head_type == "lm":
            # 语言模型头 (d_model -> vocab_size)
            self._record_ops("Head", head_layer_num, "LMHead", {
                 "mul": d_model * self.config.vocab_size * seq_len * batch_size,
                 "add": (d_model - 1) * self.config.vocab_size * seq_len * batch_size,
                 })
        elif self.config.head_type == "cls":
            # 分类头 (通常只使用 CLS token 的 d_model 维度)
            self._record_ops("Head", head_layer_num, "ClassifierHead", {
                 "mul": d_model * self.config.num_labels * 1 * batch_size,
                 "add": (d_model - 1) * self.config.num_labels * 1 * batch_size,
                 })
        elif self.config.head_type == "none":
            pass

    # **新增方法：_analyze_silu (对应原问题 2)**
    def _analyze_silu(self, layer_num: int, size: int, component_prefix=""):
        """分析SiLU激活函数的操作: SiLU(x) = x * sigmoid(x)"""
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        # 包含：1次sigmoid，1次乘法
        self._record_ops(layer_type, layer_num, f"{component_prefix}SiLU", {
            "sigmoid": size,
            "mul": size
        })

    def _analyze_gelu(self, layer_num: int, size: int, component_prefix=""):
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        # GELU 操作估算 (基于常见的多项式近似或 tanh/erf)
        # 这是一个复杂非线性函数的近似
        
        # GELU 基于 tanh 的近似 (tanh(sqrt(2/pi)*(x + 0.044715 * x^3)))
        # 我们使用一个基于 GFLOPs 估计的近似值，原代码的系数被保留
        mul_ops = 5 * size
        add_ops = 3 * size
        exp_ops = 1 * size # 来自 tanh/sigmoid 的内部计算
        div_ops = 1 * size

        self._record_ops(layer_type, layer_num, f"{component_prefix}Activation_Complex", {
            "mul": mul_ops,
            "add": add_ops,
            "exp": exp_ops,
            "div": div_ops
        })


    def full_analysis(self, input_text: Optional[str] = None, actual_token_length: Optional[int] = None, batch_size: int = 1) -> pd.DataFrame:
        """执行完整的模型操作分析流程"""
        self.operations = []

        if not isinstance(batch_size, int) or batch_size <= 0:
            print(f"警告: 指定的 batch_size 无效 ({batch_size})，必须是正整数。将使用默认值 1。")
            self.batch_size = 1
        else:
            self.batch_size = batch_size

        if input_text is not None:
            # ⚠️ 警告：使用 split() 估算 Token 数量不精确，但保留原逻辑
            self.actual_token_length = len(input_text.split()) if input_text.strip() else 0
            if self.actual_token_length > self.config.max_seq_len:
                print(f"警告: 估算 Token 长度 ({self.actual_token_length}) 超过模型最大序列长度 ({self.config.max_seq_len})。计算将使用有效序列长度 ({self._get_seq_len()})。")
        elif actual_token_length is not None:
            if not isinstance(actual_token_length, int) or actual_token_length < 0:
                print(f"警告: 指定的实际 Token 长度无效 ({actual_token_length})，必须是非负整数。将使用模型最大序列长度 ({self.config.max_seq_len})。")
                self.actual_token_length = self.config.max_seq_len
            else:
                self.actual_token_length = actual_token_length
                if self.actual_token_length > self.config.max_seq_len:
                    print(f"警告: 指定的实际 Token 长度 ({self.actual_token_length}) 超过模型最大序列长度 ({self.config.max_seq_len})。计算将使用有效序列长度 ({self._get_seq_len()})。")
        else:
            self.actual_token_length = self.config.max_seq_len
            print(f"未指定输入文本或实际 Token 长度，使用模型最大序列长度 ({self.config.max_seq_len}) 作为有效序列长度进行操作计数估算。")

        try:
            self._analyze_embedding()

            for layer in range(1, self.config.num_layers + 1):
                self.analyze_layer(layer)

            self._analyze_output_head()

            return pd.DataFrame(self.operations)
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
            if self.operations:
                return pd.DataFrame(self.operations)
            raise

    def analyze_layer(self, layer_num: int):
        """分析单个编码器或解码器层"""
        layer_type = "Decoder" if self.config.is_decoder else "Encoder"
        d_model = self.config.hidden_size
        seq_len = self._get_seq_len()
        batch_size = self._get_batch_size()
        
        # --- 核心架构判断和顺序调整 ---
        
        # **逻辑强化：将 Qwen/LLaMA/GPT 风格的 Pre-RMSNorm/Pre-LN 结构作为主要判断依据**
        is_qwen_like = (self.config.is_decoder and self.config.use_rms_norm and 
                        not self.config.has_cross_attention)

        is_t5_model = self.config.model_type == "T5"

        if is_qwen_like:
            # 针对类似 LLaMA/GPT/Qwen 风格的 Pre-RMSNorm 结构 (Pre-LN)
            
            # 1. Pre-Attention Norm
            self._analyze_layernorm(layer_num, "pre_attn")
            
            # 2. Self-Attention 块
            self._analyze_attention(layer_num, is_cross=False)
            # Add Self-Attention Residual Connection
            self._record_ops(layer_type, layer_num, "SelfAttention_Residual", {
                "add": d_model * seq_len * batch_size
            })

            # 3. Pre-FFN Norm
            self._analyze_layernorm(layer_num, "pre_ffn")
            
            # 4. FFN 块
            self._analyze_ffn(layer_num)
            # Add FFN Residual Connection
            self._record_ops(layer_type, layer_num, "FFN_Residual", {
                "add": d_model * seq_len * batch_size
            })

        elif is_t5_model:
            # T5 架构的特殊处理
            
            # T5 Encoder Path (近似)
            if not self.config.is_decoder:
                self._analyze_layernorm(layer_num, "pre_attn")
                self._analyze_attention(layer_num, is_cross=False)
                self._record_ops(layer_type, layer_num, "SelfAttention_Residual", {"add": d_model * seq_len * batch_size})
                self._analyze_layernorm(layer_num, "post_attn") # T5 Post-LN 在 Attn 之后
                
                self._analyze_layernorm(layer_num, "pre_ffn")
                self._analyze_ffn(layer_num)
                self._record_ops(layer_type, layer_num, "FFN_Residual", {"add": d_model * seq_len * batch_size})
                self._analyze_layernorm(layer_num, "post_ffn")
                
            # T5 Decoder Path (包含 Cross-Attention)
            else:
                # 1. Self-Attention 
                self._analyze_layernorm(layer_num, "pre_attn")
                self._analyze_attention(layer_num, is_cross=False)
                self._record_ops(layer_type, layer_num, "SelfAttention_Residual", {"add": d_model * seq_len * batch_size})
                
                # 2. Cross-Attention
                self._analyze_layernorm(layer_num, "pre_cross")
                self._analyze_attention(layer_num, is_cross=True)
                self._record_ops(layer_type, layer_num, "CrossAttention_Residual", {"add": d_model * seq_len * batch_size})
                self._analyze_layernorm(layer_num, "post_cross")

                # 3. FFN
                self._analyze_layernorm(layer_num, "pre_ffn")
                self._analyze_ffn(layer_num)
                self._record_ops(layer_type, layer_num, "FFN_Residual", {"add": d_model * seq_len * batch_size})
                self._analyze_layernorm(layer_num, "post_ffn")
                
        else:
            # 原始/默认 (如 BERT/RoBERTa Post-LN 结构)
            
            # 1. Self-Attention
            self._analyze_attention(layer_num, is_cross=False)
            # Add Self-Attention Residual Connection
            self._record_ops(layer_type, layer_num, "SelfAttention_Residual", {
                "add": d_model * seq_len * batch_size
            })
            self._analyze_layernorm(layer_num, "post_attn")

            # 2. Cross-Attention (如果适用)
            if self.config.is_decoder and self.config.has_cross_attention:
                self._analyze_attention(layer_num, is_cross=True)
                # Add Cross-Attention Residual Connection
                self._record_ops(layer_type, layer_num, "CrossAttention_Residual", {
                    "add": d_model * seq_len * batch_size
                })
                self._analyze_layernorm(layer_num, "post_cross")

            # 3. FFN
            self._analyze_ffn(layer_num)
            # Add FFN Residual Connection
            self._record_ops(layer_type, layer_num, "FFN_Residual", {
                "add": d_model * seq_len * batch_size
            })
            self._analyze_layernorm(layer_num, "post_ffn")


        # 4. 其他通用组件
        if self.config.use_relative_position:
             self._analyze_relative_position(layer_num)

        self._analyze_adapter(layer_num)


def create_model_config(model_name: str) -> ModelConfig:
    """根据预设的模型名称创建 ModelConfig 实例"""
    common_params = {
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "intermediate_size": 3072,
        "max_seq_len": 512,
    }
    
    # Qwen 系列模型的通用配置
    qwen_base_config = {
        "model_type": "Qwen2",
        "is_decoder": True,
        "rotary_embedding": True,
        "use_rms_norm": True,
        "head_type": "lm",
        # Qwen使用SwiGLU/SiLU，这里使用'swiglu'名称，并在分析器中精确计算
        "activation_function": "swiglu",
        "max_seq_len": 32768,
        "vocab_size": 151936,
    }

    if model_name == "Qwen2.5-0.5B":
        # 用户的精确配置 (0.5B)
        return ModelConfig(
            num_layers=24,
            hidden_size=896,
            num_heads=14,
            num_key_value_heads=2, # GQA
            intermediate_size=4864,
            **qwen_base_config
        )
    elif model_name == "Qwen2.5-1.5B":
        # 用户的精确配置 (1.5B)
        return ModelConfig(
            num_layers=28,
            hidden_size=1536,
            num_heads=12,
            num_key_value_heads=2, # GQA
            intermediate_size=8960,
            **qwen_base_config
        )
    elif model_name == "Qwen2.5-3B":
        # 用户的精确配置 (3B)
        return ModelConfig(
            num_layers=36,
            hidden_size=2048,
            num_heads=16,
            num_key_value_heads=2, # GQA
            intermediate_size=11008,
            **qwen_base_config
        )
    elif model_name == "Qwen2.5-7B":
        # 用户的精确配置 (7B)
        return ModelConfig(
            num_layers=28,
            hidden_size=3584,
            num_heads=28,
            num_key_value_heads=4, # GQA
            intermediate_size=18944,
            **qwen_base_config
        )
    
    # --- 原有模型配置保持不变 ---
    elif model_name == "PubMedBert":
        return ModelConfig(
            model_type="PubMedBert",
            vocab_size=30522,
            position_embedding_size=512,
            head_type="cls",
            **common_params
        )
    elif model_name == "CodeBert":
        return ModelConfig(
            model_type="CodeBert",
            has_adapters=True,
            adapter_size=64,
            vocab_size=50265,
            position_embedding_size=514,
            head_type="cls",
            **common_params
        )
    elif model_name == "Roberta":
        return ModelConfig(
            model_type="Roberta",
            vocab_size=50265,
            position_embedding_size=514,
            head_type="cls",
            **common_params
        )
    elif model_name == "T5encoder":
        return ModelConfig(
            model_type="T5",
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            intermediate_size=3072,
            vocab_size=32128,
            max_seq_len=512,
            position_embedding_size=512,
            is_decoder=False,
            has_cross_attention=False,
            use_relative_position=True,
            use_rms_norm=True,
            head_type="none",
        )
    elif model_name == "T5decoder":
        return ModelConfig(
            model_type="T5",
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            intermediate_size=3072,
            vocab_size=32128,
            max_seq_len=512,
            position_embedding_size=512,
            is_decoder=True,
            has_cross_attention=True,
            use_relative_position=True,
            use_rms_norm=True,
            head_type="lm",
        )
    elif model_name == "GPT2":
        return ModelConfig(
            model_type="GPT2",
            num_layers=12,
            hidden_size=768,
            num_heads=12,
            intermediate_size=3072,
            vocab_size=50257,
            max_seq_len=1024,
            position_embedding_size=1024,
            is_decoder=True,
            head_type="lm",
        )
    elif model_name == "Bert_small":
        return ModelConfig(
            model_type="Bert",
            num_layers=4,
            hidden_size=512,
            num_heads=8,
            intermediate_size=2048,
            vocab_size=30522,
            position_embedding_size=512,
            head_type="cls",
            max_seq_len=512,
        )
    elif model_name == "Bert_medium":
        return ModelConfig(
            model_type="Bert",
            num_layers=8,
            hidden_size=512,
            num_heads=8,
            intermediate_size=2048,
            vocab_size=30522,
            position_embedding_size=512,
            head_type="cls",
            max_seq_len=512,
        )
    elif model_name == "Bert_base":
        return ModelConfig(
            model_type="Bert",
            num_layers=12,
            hidden_size=768,
            num_heads=12,
            intermediate_size=3072,
            vocab_size=30522,
            position_embedding_size=512,
            head_type="cls",
            max_seq_len=512,
        )
    else:
        raise ValueError(f"模型名称 {model_name} 不受支持。请选择 'PubMedBert', 'CodeBert', 'Roberta', 'T5encoder', 'T5decoder', 'GPT2', 'Bert_small', 'Bert_medium', 'Bert_base', 'Qwen2.5-0.5B', 'Qwen2.5-1.5B', 'Qwen2.5-3B', 'Qwen2.5-7B' 中的一个。")


# --- 主程序 ---
if __name__ == "__main__":
    start_time = time.time()
    SUPPORTED_MODELS = [
        "PubMedBert", "CodeBert", "Roberta", "T5encoder", "T5decoder",
        "GPT2", "Bert_small", "Bert_medium", "Bert_base",
        # Qwen 2.5 系列模型
        "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B"
    ]

    INPUT_DIRECTORY = "./model_inputs/"
    BASE_OUTPUT_DIRECTORY = "./model_processing/"

    print("🛠️ 可用模型操作分析工具:")
    for i, model_name in enumerate(SUPPORTED_MODELS, 1):
        print(f"{i}. {model_name}")

    selected_model_name = None

    while True:
        try:
            choice = input(f"请输入要分析的模型编号 (1-{len(SUPPORTED_MODELS)}) 或名称: ").strip()
            if choice.isdigit():
                choice_index = int(choice) - 1
                if 0 <= choice_index < len(SUPPORTED_MODELS):
                    selected_model_name = SUPPORTED_MODELS[choice_index]
                    break
                else:
                    print("无效的编号，请重新输入。")
            elif choice in SUPPORTED_MODELS:
                selected_model_name = choice
                break
            else:
                print("无效的模型名称，请重新输入或选择列表中的编号。")
        except EOFError:
            print("\n输入结束。")
            exit()
        except Exception as e:
            print(f"读取输入时发生错误: {e}")
            exit()

    try:
        selected_config = create_model_config(selected_model_name)
    except ValueError as ve:
        print(f"❌ 创建模型配置失败: {ve}")
        exit()

    input_file_path = os.path.join(INPUT_DIRECTORY, f"{selected_model_name}_input.txt")
    output_dir = os.path.join(BASE_OUTPUT_DIRECTORY, f"{selected_model_name}_detailed_ops")

    if not os.path.exists(INPUT_DIRECTORY):
        os.makedirs(INPUT_DIRECTORY)
        print(f"创建输入目录: {INPUT_DIRECTORY}")
        
    if not os.path.exists(input_file_path):
        print(f"❌ 输入文件 '{input_file_path}' 不存在。已为您创建空文件。")
        print("请在文件中添加一些文本行，然后重新运行。")
        try:
            with open(input_file_path, 'w', encoding='utf-8') as f:
                f.write("这是一个默认的输入文本，用于估算操作数。\n")
        except Exception as e:
             print(f"创建文件失败: {e}")
        exit()

    input_lines = []
    num_lines_to_read = 10

    try:
        with open(input_file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < num_lines_to_read:
                    stripped_line = line.strip()
                    if stripped_line:
                        input_lines.append(stripped_line)
                    else:
                        break
                else:
                    break
        if len(input_lines) < num_lines_to_read:
             print(f"⚠️ 输入文件 '{input_file_path}' 只包含 {len(input_lines)} 行非空文本。将只处理这些行。")
    except Exception as e:
        print(f"❌ 读取输入文件失败: {e}")
        exit()

    if not input_lines:
        print("❌ 输入文件为空或未能读取任何有效行。")
        exit()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")

    print(f"\n开始处理 {len(input_lines)} 行输入文本，为模型 {selected_model_name} 生成详细操作报告...")

    for i, input_text in enumerate(input_lines, start=1):
        print(f"\n--- 处理输入 {i}/{len(input_lines)} ---")
        print(f"输入文本: \"{input_text[:100]}...\"")
        print(f"使用 Batch Size: 1")

        try:
            analyzer = PreciseLayerAnalyzer(selected_config)
            df = analyzer.full_analysis(input_text=input_text, batch_size=1)

            excel_filename = f"{selected_model_name}_input_{i}_detailed_ops.xlsx"
            excel_output_path = os.path.join(output_dir, excel_filename)

            df.to_excel(excel_output_path, index=False)
            print(f"✅ 已生成分析报告: {excel_output_path}")

        except ValueError as ve:
            print(f"处理输入 {i} 时配置错误: {ve}")

    print("\n所有输入文本的详细操作分析流程结束。")
    end_time = time.time()
    print(f"程序运行时间：{end_time - start_time:.4f} 秒")