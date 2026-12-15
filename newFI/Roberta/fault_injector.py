import os
import csv
from typing import Optional, Dict, Any, List, Union, Tuple

import numpy as np
import torch
import torch.nn as nn

# --- 1. 核心位翻转工具 (与原代码一致) ---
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

    # numpy.random.randint 保持不变，它将使用未设定的状态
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

    # 使用 torch 的随机函数来代替 Python 的 random.randint
    ridx = torch.randint(0, indices.size(0), (1,)).item()
    target_idx = tuple(indices[ridx].tolist())

    device = t.device
    original_value = float(t[target_idx].item())
    selected_bit = torch.randint(0, 32, (1,)).item() # 使用 torch 的随机函数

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


# --- 2. 通用故障注入器类 (已添加调试打印和 2D 张量支持) ---

class FaultInjector:
    def __init__(
        self,
        model: nn.Module,
        output_csv_path: str,
        inject_mode: str = "single",
        inject_stages: List[str] = None,
        bitflip_prob: float = 0.01,
    ):
        self.model = model
        self.p = float(bitflip_prob)
        self.inject_mode = inject_mode
        self.inject_stages = set(inject_stages) if inject_stages is not None else None
        self.output_csv_path = output_csv_path

        self.enabled = False
        self.has_injected_in_run = False
        self.last_flip_info: Optional[Dict[str, Any]] = None

        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._csv_file = None
        self._csv_writer = None

        self._setup_logging() # 文件打开

        self.injection_target: Optional[Dict[str, Any]] = None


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
            
            # --- 调试检查点 1：Hook 是否应该执行 ---
            if not self.enabled:
                return None
            if self.inject_mode == "single" and self.has_injected_in_run:
                return None
            if self.inject_stages is not None and stage not in self.inject_stages:
                return None

            tensor_to_inject = input_or_output[0] if hook_type == "forward_pre" else output
            
            # --- 调试检查点 2：张量格式检查 ---
            if not isinstance(tensor_to_inject, torch.Tensor):
                print(f"🛑 [DEBUG-EXIT-2] Module '{module.__class__.__name__}' output is not a Tensor.")
                return None
            if tensor_to_inject.dtype != torch.float32:
                print(f"🛑 [DEBUG-EXIT-2] Module '{module.__class__.__name__}' output dtype is {tensor_to_inject.dtype}, not float32.")
                return None

            try:
                mask = torch.zeros_like(tensor_to_inject, dtype=torch.bool)
                indices_for_log = {"batch_idx": -1, "head_idx": -1, "query_token_idx": -1, "key_or_feature_idx": -1}
                
                if tensor_to_inject.ndim == 4:
                    B, H, S, D = tensor_to_inject.shape
                    b = torch.randint(0, B, (1,)).item()
                    h = torch.randint(0, H, (1,)).item()
                    s = torch.randint(0, S, (1,)).item()
                    mask[b, h, s, :] = True
                    indices_for_log.update({"batch_idx": b, "head_idx": h, "query_token_idx": s})
                elif tensor_to_inject.ndim == 3:
                    B, S, D = tensor_to_inject.shape
                    b = torch.randint(0, B, (1,)).item()
                    s = torch.randint(0, S, (1,)).item()
                    mask[b, s, :] = True
                    indices_for_log.update({"batch_idx": b, "query_token_idx": s})
                elif tensor_to_inject.ndim == 2: # <-- 新增 2D 支持
                    B, D = tensor_to_inject.shape
                    b = torch.randint(0, B, (1,)).item()
                    d = torch.randint(0, D, (1,)).item() 
                    mask[b, d] = True
                    indices_for_log.update({"batch_idx": b, "key_or_feature_idx": d})
                else:
                    # --- 调试检查点 3A：维度不匹配 ---
                    print(f"🛑 [DEBUG-EXIT-3A] Module '{module.__class__.__name__}' output shape {tensor_to_inject.shape} is neither 2D, 3D nor 4D.")
                    return None
                    
            except Exception as e:
                # --- 调试检查点 3B：Mask 生成异常 ---
                print(f"🛑 [DEBUG-EXIT-3B] Module '{module.__class__.__name__}' failed to generate mask/indices (Shape: {tensor_to_inject.shape}): {e}")
                return None
                
            flip_result = self._apply_bitflip(module.__class__.__name__, tensor_to_inject, mask, stage)
            
            # --- 调试检查点 4：位翻转工具返回 None ---
            if not flip_result: 
                 print(f"🛑 [DEBUG-EXIT-4] Module '{module.__class__.__name__}' _apply_bitflip returned None (No valid injection point found in mask).")
                 return None
                 
            # 成功注入，设置状态
            self.last_flip_info = {
                "module_name": module.__class__.__name__,
                "stage": stage,
                "hook_type": hook_type,
                "input_shape": str(tensor_to_inject.shape),
                **flip_result,
                **indices_for_log
            }
            self.has_injected_in_run = True

            if hook_type == "forward_pre":
                modified_input = list(input_or_output)
                modified_input[0] = tensor_to_inject
                return tuple(modified_input)
            else:
                return tensor_to_inject

        handle = target_module.register_forward_hook(hook_fn) if hook_type == "forward" else target_module.register_forward_pre_hook(hook_fn)
        self._hooks.append(handle)
        self.injection_target = {"module": target_module, "stage": stage, "hook_type": hook_type}


    def _apply_bitflip(self, module_name: str, tensor: torch.Tensor, mask: torch.Tensor, stage: str) -> Optional[Dict[str, Any]]:
        """根据模式执行 bitflip 并返回翻转信息（或 None）。"""
        if self.inject_mode == "prob":
            bitflip_fp32_inplace(tensor, mask, self.p)
            return {"type": "prob", "prob": self.p}
        else:
            flip_result = bitflip_fp32_single(tensor, mask)
            return flip_result

    def log_sdc_info(self, run_id, input_text, original_next_token, faulty_next_token, is_sdc, layer_idx: int = -1):
        """将一次 run 的信息写入 CSV（依赖 last_flip_info）。"""
        if not self._csv_writer or self._csv_file is None:
            print(f"[Warning] CSV writer not available, skipping log (run_id={run_id}).")
            return
        if getattr(self._csv_file, "closed", True):
            print(f"[Warning] CSV file already closed, skipping log (run_id={run_id}).")
            return

        flip_info = self.last_flip_info or {}
        
        # 调试：如果 last_flip_info 为空，打印警告 (对应 CSV 中的 N/A)
        if not flip_info:
            print(f"⚠️ *** N/A WARNING *** Run {run_id} logged N/A because self.last_flip_info was None (Likely due to EXIT-3A/2/4 in hook_fn).")
            
        row = [
            run_id,
            input_text,
            original_next_token,
            faulty_next_token,
            is_sdc,
            flip_info.get("module_name", "N/A"),
            flip_info.get("stage", "N/A"),
            flip_info.get("hook_type", "N/A"),
            flip_info.get("input_shape", "N/A"),
            flip_info.get("bit_position", -1),
            flip_info.get("original_value", "N/A"),
            flip_info.get("flipped_value", "N/A"),
            layer_idx, # <-- 使用传入的 layer_idx
            flip_info.get("batch_idx", -1),
            flip_info.get("head_idx", -1),
            flip_info.get("query_token_idx", -1),
            flip_info.get("key_or_feature_idx", -1),
        ]

        try:
            self._csv_writer.writerow(row)
            self._csv_file.flush()
        except ValueError as e:
            print(f"[Warning] CSV write error (file closed or invalid): {e}. Skipping log for run_id={run_id}.")
        except Exception as e:
            print(f"[Warning] Unexpected CSV write error: {e}")

    def reset_run_state(self):
        self.has_injected_in_run = False
        self.last_flip_info = None

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()
        return False