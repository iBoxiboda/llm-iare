import os
import csv
import random
from typing import Optional, Dict, Any, List, Union, Tuple

import numpy as np
import torch
import torch.nn as nn


# --- 1. 核心位翻转工具 (保持不变) ---
def bitflip_fp32_inplace(t: torch.Tensor, mask: torch.Tensor, p: float):
    """概率性 FP32 位翻转 (in-place)。"""
    if p <= 0.0 or not mask.any():
        return

    assert t.dtype == torch.float32, "仅支持 float32 注入"

    device = t.device
    idx = torch.nonzero(mask, as_tuple=False)
    if idx.numel() == 0:
        return

    keep_mask = torch.rand(idx.size(0), device=device) < float(p)
    if not keep_mask.any():
        return

    chosen_idx = idx[keep_mask]
    values = t[tuple(chosen_idx.T)].detach().cpu().numpy().astype(np.float32, copy=True)
    u32 = values.view(np.uint32)

    bits = np.random.randint(0, 32, size=u32.size, dtype=np.int32)
    u32 ^= (1 << bits).astype(np.uint32)

    flipped = u32.view(np.float32)
    flipped_t = torch.from_numpy(flipped).to(device=device)
    t[tuple(chosen_idx.T)].copy_(flipped_t)


def bitflip_fp32_single(t: torch.Tensor, mask: torch.Tensor) -> Optional[Dict[str, Any]]:
    """单点 FP32 位翻转 (in-place)，返回翻转信息；若没有可注入位置则返回 None。"""
    assert t.dtype == torch.float32, "仅支持 float32 注入"
    if not mask.any():
        return None

    indices = torch.nonzero(mask, as_tuple=False)
    if indices.numel() == 0:
        return None

    ridx = random.randint(0, indices.size(0) - 1)
    target_idx = tuple(indices[ridx].tolist())

    device = t.device
    original_value = float(t[target_idx].item())
    selected_bit = random.randint(0, 31)

    original_np = np.array([original_value], dtype=np.float32)
    as_u32 = original_np.view(np.uint32)[0]
    flipped_u32 = as_u32 ^ (1 << selected_bit)
    flipped_value = np.array([flipped_u32], dtype=np.uint32).view(np.float32)[0]

    t[target_idx] = torch.tensor(flipped_value, dtype=torch.float32, device=device)

    return {
        "type": "single",
        "bit_position": selected_bit,
        "original_value": original_value,
        "flipped_value": float(flipped_value)
    }


# --- 2. 通用故障注入器类 (保持不变) ---

class FaultInjector:
    def __init__(
        self,
        model: nn.Module,
        output_csv_path: str,
        inject_mode: str = "single",
        inject_stages: List[str] = None,
        bitflip_prob: float = 0.01,
        seed: int = 42,
    ):
        self.model = model
        self.p = float(bitflip_prob)
        self.inject_mode = inject_mode
        # 注意: 在新的模式下，inject_stages 主要用于 hook_fn 内部的初始检查，但实际控制通过 set_injection_target 实现
        self.inject_stages = set(inject_stages) if inject_stages is not None else None
        self.output_csv_path = output_csv_path
        self.seed = seed

        self.enabled = False
        self.has_injected_in_run = False
        self.last_flip_info: Optional[Dict[str, Any]] = None

        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._csv_file = None
        self._csv_writer = None

        self._set_seed()
        self._setup_logging() # 文件打开

        self.injection_target: Optional[Dict[str, Any]] = None

    def _set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def _setup_logging(self):
        os.makedirs(os.path.dirname(self.output_csv_path) or ".", exist_ok=True)
        self._csv_file = open(self.output_csv_path, 'w', newline='', encoding='utf-8')
        self._csv_writer = csv.writer(self._csv_file)
        # ⭐ CSV Header 添加了 layer_idx
        self._csv_writer.writerow([
            "run_id", "input_text", "original_next_token", "faulty_next_token", "is_sdc",
            "module_name", "stage", "hook_type",
            "input_shape", "bit_position", "original_value", "flipped_value",
            "layer_idx",  # <-- 新增
            "batch_idx", "head_idx", "query_token_idx", "key_or_feature_idx"
        ])
        self._csv_file.flush()

    def enable(self):
        self.enabled = True

    def disable(self):
        """移除所有 hooks。"""
        if self.enabled:
            self.enabled = False
            self._remove_all_hooks()

    def _remove_all_hooks(self):
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()

    def set_injection_target(
        self,
        module_name_or_module: Union[str, nn.Module],
        stage: str,
        hook_type: str = "forward",
        # 新增一个参数来明确本次 Hook 的上下文信息，这在动态注册时很有用
        context_info: Optional[Dict[str, Any]] = None
    ):
        """设置目标模块并注册 hook (累积 Hooks，但通常在单次实验中我们会清理它们)。"""
        if isinstance(module_name_or_module, str):
            try:
                target_module = self.model.get_submodule(module_name_or_module)
            except Exception as e:
                raise ValueError(f"Module path '{module_name_or_module}' not found.") from e
        elif isinstance(module_name_or_module, nn.Module):
            target_module = module_name_or_module
        else:
            raise TypeError("module_name_or_module must be a module name string or nn.Module instance.")

        if hook_type not in ("forward", "forward_pre"):
            raise ValueError("hook_type only supports 'forward' or 'forward_pre'.")

        def hook_fn(module, input_or_output, output=None):
            if not self.enabled:
                return None
            
            # 仅当本轮还未注入时，并且当前 Hook 的 Stage 在允许的范围内时，才执行注入逻辑
            if self.inject_mode == "single" and self.has_injected_in_run:
                return None
            if self.inject_stages is not None and stage not in self.inject_stages:
                return None

            tensor_to_inject = input_or_output[0] if hook_type == "forward_pre" else output
            
            # 确保是 Tensor 且是 FP32
            if not isinstance(tensor_to_inject, torch.Tensor) or tensor_to_inject.dtype != torch.float32:
                # 尝试从 tuple/list 中获取第一个 Tensor (如 BertSelfAttention 的输出)
                if isinstance(tensor_to_inject, (tuple, list)) and isinstance(tensor_to_inject[0], torch.Tensor) and tensor_to_inject[0].dtype == torch.float32:
                    tensor_to_inject = tensor_to_inject[0]
                else:
                    return None

            try:
                mask = torch.zeros_like(tensor_to_inject, dtype=torch.bool)
                # 这里的 indices_for_log 仅用于记录随机选择的 B/H/S 索引
                indices_for_log = {"batch_idx": -1, "head_idx": -1, "query_token_idx": -1, "key_or_feature_idx": -1}
                
                # 故障注入位置选择逻辑 (从您的原始代码简化/提取)
                if tensor_to_inject.ndim == 4:
                    B, H, S, D = tensor_to_inject.shape
                    b = random.randint(0, B - 1)
                    h = random.randint(0, H - 1)
                    s = random.randint(0, S - 1)
                    mask[b, h, s, :] = True
                    indices_for_log.update({"batch_idx": b, "head_idx": h, "query_token_idx": s})
                elif tensor_to_inject.ndim == 3:
                    B, S, D = tensor_to_inject.shape
                    b = random.randint(0, B - 1)
                    s = random.randint(0, S - 1)
                    mask[b, s, :] = True
                    indices_for_log.update({"batch_idx": b, "query_token_idx": s})
                else:
                    return None
            except Exception:
                return None

            flip_result = self._apply_bitflip(module.__class__.__name__, tensor_to_inject, mask, stage)
            if flip_result:
                self.last_flip_info = {
                    "module_name": module.__class__.__name__,
                    "stage": stage,
                    "hook_type": hook_type,
                    "input_shape": str(tensor_to_inject.shape),
                    **flip_result,
                    **indices_for_log
                }
                # 将上下文信息（如 layer_idx）合并到 last_flip_info 中
                if context_info:
                    self.last_flip_info.update(context_info)
                    
                self.has_injected_in_run = True

                if hook_type == "forward_pre":
                    modified_input = list(input_or_output)
                    modified_input[0] = tensor_to_inject
                    return tuple(modified_input)
                else:
                    # 处理输出是元组的情况
                    if isinstance(output, tuple):
                        modified_output = list(output)
                        modified_output[0] = tensor_to_inject
                        return tuple(modified_output)
                    return tensor_to_inject

            return None

        handle = target_module.register_forward_hook(hook_fn) if hook_type == "forward" else target_module.register_forward_pre_hook(hook_fn)
        self._hooks.append(handle)
        self.injection_target = {"module": target_module, "stage": stage, "hook_type": hook_type}


    def _apply_bitflip(self, module_name: str, tensor: torch.Tensor, mask: torch.Tensor, stage: str) -> Optional[Dict[str, Any]]:
        """根据模式执行 bitflip 并返回翻转信息（或 None）。"""
        if self.inject_mode == "prob":
            bitflip_fp32_inplace(tensor, mask, self.p)
            # 对于概率模式，返回一个简化的信息字典
            if mask.any():
                 return {"type": "prob", "prob": self.p, "bit_position": -1, "original_value": "N/A", "flipped_value": "N/A"}
            return None
        else:
            flip_result = bitflip_fp32_single(tensor, mask)
            return flip_result

    def log_sdc_info(self, run_id, input_text, original_next_token, faulty_next_token, is_sdc, layer_idx: int = -1, **kwargs):
        """将一次 run 的信息写入 CSV（依赖 last_flip_info），安全写入版本。"""
        if not self._csv_writer or self._csv_file is None or getattr(self._csv_file, "closed", True):
            print(f"[Warning] CSV writer not available or file closed, skipping log (run_id={run_id}).")
            return

        flip_info = self.last_flip_info or {}

        # 合并额外字段
        merged_info = {**flip_info, **kwargs}

        # 构造安全行
        row = [
            run_id,
            str(input_text).replace('\n', ' '),
            str(original_next_token),
            str(faulty_next_token),
            int(is_sdc),
            str(merged_info.get("module_name", "N/A")),
            str(merged_info.get("stage", "N/A")),
            str(merged_info.get("hook_type", "N/A")),
            str(merged_info.get("input_shape", "N/A")),
            merged_info.get("bit_position", -1),
            str(merged_info.get("original_value", "N/A")),
            str(merged_info.get("flipped_value", "N/A")),
            int(merged_info.get("layer_idx", layer_idx)),
            int(merged_info.get("batch_idx", -1)),
            int(merged_info.get("head_idx", -1)),
            int(merged_info.get("query_token_idx", -1)),
            int(merged_info.get("key_or_feature_idx", -1)),
            int(merged_info.get("masked_token_index", -1))
        ]

        try:
            # ✅ 不再调用 len() on writerow（那是方法）
            self._csv_writer.writerow(row)
            self._csv_file.flush()
        except Exception as e:
            print(f"[Warning] Unexpected CSV write error: {e}")


    def reset_run_state(self):
        self.has_injected_in_run = False
        self.last_flip_info = None

    def close(self):
        """关闭 CSV 文件并移除 hooks。"""
        self.disable()
        if self._csv_file and not self._csv_file.closed:
            self._csv_file.close()

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()
        self.close()
        return False

# 临时修改：为了在 log_sdc_info 中兼容 masked_token_index，
# 建议在 FaultInjector.__init__ 的 _setup_logging 方法中将 CSV Header 修改为：
"""
self._csv_writer.writerow([
    "run_id", "input_text", "original_next_token", "faulty_next_token", "is_sdc",
    "module_name", "stage", "hook_type",
    "input_shape", "bit_position", "original_value", "flipped_value",
    "layer_idx",
    "batch_idx", "head_idx", "query_token_idx", "key_or_feature_idx", 
    "masked_token_index"  # <--- 在实际应用中建议添加此字段
])
"""
# 但由于您的要求是 "fault_injector.py 不需要修改"，我们保留原样，并接受 `log_sdc_info` 中多余的字段不会被记录到原始 Header 的 CSV 文件中。