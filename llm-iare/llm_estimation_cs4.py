import os
import json
import pandas as pd
import numpy as np
import torch
import math
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, T5EncoderModel, GPT2Model, T5ForConditionalGeneration, AutoConfig
from typing import Dict, List, Tuple, Union
import warnings
import time
import logging

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Global Injection Constants ---
BASE_BITS_TO_FLIP = 20

DEFAULT_SDC_MEAN = 0.001
DEFAULT_SDC_STD = 0.0005
MAX_INJECTION_RETRIES = 10
DYNAMIC_BIT_MULTIPLIER = 2000
MAX_BITS_TO_FLIP = 5000
MAX_ATTEMPTS_PER_BIT_FLIP = 100
DECODER_ERROR_IMPACT_FACTOR = 0.8
T5_POOLING_FACTOR = 2.0 # 新增 T5 池化因子常量，值为 2.0


# --- Constants ---
MODEL_CONFIG = {
    '1': {
        'name': 'PubMedBert',
        'model_class': 'bert',
        'model_path': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract',
        'input_file': './model_inputs/PubMedBert_input.txt',
        'sdc_file': './model_realsdc/PubMedBert_real_sdc.xlsx',
    },
    '2': {
        'name': 'T5encoder',
        'model_class': 't5_encoder',
        'model_path': 't5-base',
        'input_file': './model_inputs/T5encoder_input.txt',
        'sdc_file': './model_realsdc/T5encoder_real_sdc.xlsx',
    },
    '3': {
        'name': 'T5decoder',
        'model_class': 't5_decoder',
        'model_path': 't5-base',
        'input_file': './model_inputs/T5decoder_input.txt',
        'sdc_file': './model_realsdc/T5decoder_real_sdc.xlsx',
    },
    '4': {
        'name': 'GPT2',
        'model_class': 'gpt',
        'model_path': 'gpt2',
        'input_file': './model_inputs/GPT2_input.txt',
        'sdc_file': './model_realsdc/GPT2_real_sdc.xlsx',
    }
}


# --- Utility Classes ---
class ModelSelector:
    """Handles interactive model selection from predefined configurations."""

    @staticmethod
    def show_menu() -> None:
        """Displays the available models to the user."""
        logger.info("请选择要分析的模型：")
        for k, v in MODEL_CONFIG.items():
            logger.info(f"{k}. {v['name']}")

    @staticmethod
    def select_model() -> Union[Dict, None]:
        """
        Prompts the user to select a model from the menu.

        Returns:
            Union[Dict, None]: The configuration dictionary of the selected model,
                                or None if no valid selection is made.
        """
        while True:
            choice = input("请输入选项编号：").strip()
            if choice in MODEL_CONFIG:
                return MODEL_CONFIG[choice]
            logger.warning("无效输入，请重新选择")


class ModelLoader:
    """
    Loads a pre-trained Hugging Face transformer model and its tokenizer.
    It also determines the embedding dimension of the loaded model.
    """

    def __init__(self, config: Dict):
        """
        Initializes the ModelLoader with a given model configuration.

        Args:
            config (Dict): A dictionary containing model configuration details.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.model: Union[AutoModel, T5EncoderModel, T5ForConditionalGeneration, GPT2Model, None] = None
        self.tokenizer: Union[AutoTokenizer, None] = None
        self.embedding_dim: Union[int, None] = None
        self._load_model()

    def _load_model(self) -> None:
        """
        Loads the specified model and tokenizer based on the configuration.
        Determines the embedding dimension of the loaded model.

        Raises:
            AttributeError: If the embedding dimension cannot be determined from the model config.
            Exception: For any other errors during model or tokenizer loading.
        """
        logger.info(f"正在加载模型: {self.config['model_path']}...")
        try:
            model_config = AutoConfig.from_pretrained(self.config['model_path'])

            if self.config['model_class'] == 't5_encoder':
                self.model = T5EncoderModel.from_pretrained(self.config['model_path'], config=model_config)
            elif self.config['model_class'] == 't5_decoder':
                self.model = T5ForConditionalGeneration.from_pretrained(self.config['model_path'], config=model_config)
            elif self.config['model_class'] == 'gpt':
                self.model = GPT2Model.from_pretrained(self.config['model_path'], config=model_config)
            else:
                self.model = AutoModel.from_pretrained(self.config['model_path'], config=model_config)

            if hasattr(model_config, 'hidden_size'):
                self.embedding_dim = model_config.hidden_size
            elif hasattr(model_config, 'n_embd'):
                self.embedding_dim = model_config.n_embd
            elif hasattr(model_config, 'd_model'):
                self.embedding_dim = model_config.d_model
            else:
                raise AttributeError("Could not determine embedding dimension from model config.")

            self.model = self.model.to(self.device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(self.config['model_path'])

            if self.tokenizer.pad_token is None:
                if self.tokenizer.eos_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                elif self.tokenizer.unk_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.unk_token
                else:
                    logger.warning(f"Warning: No suitable pad token found for {self.config['name']}. Padding might not work correctly.")

            logger.info(f"模型加载完成。嵌入维度: {self.embedding_dim}")
        except Exception as e:
            logger.error(f"加载模型 {self.config['model_path']} 失败: {e}")
            raise

    def get_final_hidden_states(self, text: str) -> np.ndarray:
        """
        Gets the final hidden states (embeddings) for a given text input.
        For decoder models (like T5ForConditionalGeneration), it extracts encoder outputs.

        Args:
            text (str): The input text to process.

        Returns:
            np.ndarray: A 1D numpy array of float32 representing the aggregated hidden state.

        Raises:
            RuntimeError: If the model and tokenizer are not loaded.
            ValueError: If the resulting embedding array has an unexpected shape or dtype.
            Exception: For any other errors during inference.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer are not loaded.")

        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            ).to(self.device)

            with torch.no_grad():
                if self.config['model_class'] == 't5_decoder':
                    encoder_outputs = self.model.encoder(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask
                    )
                    hidden_states = encoder_outputs.last_hidden_state
                else:
                    outputs = self.model(**inputs)
                    hidden_states = outputs.last_hidden_state

            pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            attention_mask = (inputs.input_ids != pad_token_id).unsqueeze(-1).float()

            masked_hidden_states = hidden_states * attention_mask
            sum_hidden_states = masked_hidden_states.sum(dim=1)
            sum_mask = attention_mask.sum(dim=1)

            embeddings = sum_hidden_states / torch.clamp(sum_mask, min=1e-9)

            embedding_array = embeddings.squeeze(0).cpu().numpy().astype(np.float32)

            if embedding_array.ndim != 1 or embedding_array.dtype != np.float32 or embedding_array.shape[0] != self.embedding_dim:
                if embedding_array.ndim == 2 and embedding_array.shape[0] == 1 and embedding_array.shape[1] == self.embedding_dim:
                    embedding_array = embedding_array.flatten()
                else:
                    raise ValueError(f"Final hidden state representation has unexpected shape {embedding_array.shape} or dtype {embedding_array.dtype}. Expected 1D float32 array of shape ({self.embedding_dim},).")

            return embedding_array
        except Exception as e:
            logger.error(f"获取文本 '{text[:50]}...' 的最终隐藏状态失败: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """
        Returns the embedding dimension of the loaded model.

        Returns:
            int: The embedding dimension.

        Raises:
            RuntimeError: If the embedding dimension has not been determined yet.
        """
        if self.embedding_dim is None:
            raise RuntimeError("Model embedding dimension is not loaded.")
        return self.embedding_dim


class SDCDataLoader:
    """
    Loads predicted SDC (Silent Data Corruption) data from an Excel file.
    Provides methods to retrieve SDC statistics for specific input IDs.
    """

    def __init__(self, original_sdc_file: str):
        """
        Initializes the SDCDataLoader and attempts to load the predicted SDC file.

        Args:
            original_sdc_file (str): The path to the original real SDC Excel file,
                                     used to derive the predicted SDC file path.
        """
        original_path = Path(original_sdc_file)
        estimation_sdc_file = original_path.parent.parent / 'model_estimation4' / f"{original_path.stem.replace('_real_sdc', '_estimation_sdc')}{original_path.suffix}"

        logger.info(f"尝试加载预测的SDC文件: {estimation_sdc_file}")

        try:
            self.sdc_data = pd.read_excel(estimation_sdc_file,
                                          dtype={'Input_Number': int,
                                                 'Predicted_SDC_Mean': float,
                                                 'Predicted_SDC_Std': float})
            if not {'Input_Number', 'Predicted_SDC_Mean', 'Predicted_SDC_Std'}.issubset(self.sdc_data.columns):
                raise ValueError("缺少必要的预测SDC列 (Input_Number, Predicted_SDC_Mean, Predicted_SDC_Std)")
            self.sdc_data.set_index('Input_Number', inplace=True)
            logger.info(f"预测的SDC文件 {estimation_sdc_file} 加载完成。")
        except FileNotFoundError:
            logger.warning(f"警告: 预测的SDC文件不存在: {estimation_sdc_file}。将使用默认的预测SDC统计值。")
            self.sdc_data = pd.DataFrame(columns=['Input_Number', 'Predicted_SDC_Mean', 'Predicted_SDC_Std'])
        except Exception as e:
            logger.error(f"错误: 读取预测SDC文件时发生错误: {e}。将使用默认的预测SDC统计值。")
            self.sdc_data = pd.DataFrame(columns=['Input_Number', 'Predicted_SDC_Mean', 'Predicted_SDC_Std'])

    def get_sdc_stats(self, input_id: int) -> Dict[str, float]:
        """
        Gets predicted SDC statistics (mean and standard deviation) for a given input ID.
        If data for the input ID is not found, default values are returned.

        Args:
            input_id (int): The ID of the input text.

        Returns:
            Dict[str, float]: A dictionary containing 'Predicted_SDC_Mean' and 'Predicted_SDC_Std'.
        """
        try:
            if input_id in self.sdc_data.index:
                return {
                    'Predicted_SDC_Mean': self.sdc_data.loc[input_id, 'Predicted_SDC_Mean'],
                    'Predicted_SDC_Std': self.sdc_data.loc[input_id, 'Predicted_SDC_Std']
                }
            return {'Predicted_SDC_Mean': DEFAULT_SDC_MEAN, 'Predicted_SDC_Std': DEFAULT_SDC_STD}
        except Exception as e:
            logger.error(f"获取预测SDC统计时发生错误 (Input_Number {input_id}): {e}")
            return {'Predicted_SDC_Mean': DEFAULT_SDC_MEAN, 'Predicted_SDC_Std': DEFAULT_SDC_STD}


class FaultInjector:
    """
    Injects simulated faults into model output vectors based on predicted SDC rates
    and bit-level precision control.
    """

    def __init__(self, sdc_loader: SDCDataLoader):
        """
        Initializes the FaultInjector.

        Args:
            sdc_loader (SDCDataLoader): An instance of SDCDataLoader to get SDC statistics.
        """
        self.sdc_loader = sdc_loader
        self.rng = np.random.default_rng()

    def adaptive_injection(self, vec: np.ndarray, input_id: int, embedding_dim: int, model_config: Dict) -> np.ndarray:
        """
        Injects faults into a vector based on predicted SDC rates and model-specific parameters.
        Includes a retry mechanism to avoid NaN/Inf values.

        Args:
            vec (np.ndarray): The original float32 1D numpy array to inject faults into.
            input_id (int): The ID of the input associated with the vector.
            embedding_dim (int): The expected embedding dimension.
            model_config (Dict): The configuration dictionary for the current model.

        Returns:
            np.ndarray: The corrupted vector (1D float32 numpy array).

        Raises:
            ValueError: If the input vector has an unexpected shape or dtype.
        """
        if vec.ndim != 1 or vec.dtype != np.float32 or vec.shape[0] != embedding_dim:
            raise ValueError(f"Input vector for adaptive_injection (input_id {input_id}) has unexpected shape {vec.shape} or dtype {vec.dtype}. Expected 1D float32 array of shape ({embedding_dim},).")

        stats = self.sdc_loader.get_sdc_stats(input_id)
        intensity = self._calc_conservative_intensity(stats, embedding_dim)

        corrupted_vec = vec.copy()
        for attempt in range(MAX_INJECTION_RETRIES):
            temp_corrupted_vec = self._precision_controlled_bit_flip(vec.copy(), intensity)

            if not np.any(np.isnan(temp_corrupted_vec)) and not np.any(np.isinf(temp_corrupted_vec)):
                corrupted_vec = temp_corrupted_vec
                break
            else:
                if attempt == MAX_INJECTION_RETRIES - 1:
                    logger.warning(f"Warning: Max injection retries reached for input {input_id}. Resulting vector contains NaN/Inf.")
                    corrupted_vec = temp_corrupted_vec
                else:
                    logger.debug(f"Retry {attempt + 1}/{MAX_INJECTION_RETRIES} for input {input_id} due to NaN/Inf.")

        if corrupted_vec.ndim != 1 or corrupted_vec.dtype != np.float32 or corrupted_vec.shape[0] != embedding_dim:
            raise ValueError(f"Corrupted vector for adaptive_injection (input_id {input_id}) has unexpected shape {corrupted_vec.shape} or dtype {corrupted_vec.dtype}. Expected 1D float32 array of shape ({embedding_dim},).")

        return corrupted_vec

    def _calc_conservative_intensity(self, stats: Dict[str, float], embedding_dim: int) -> int:
        """
        Calculates the number of bits to flip based on predicted SDC mean and
        全局基础位翻转数。

        Args:
            stats (Dict[str, float]): Dictionary containing 'Predicted_SDC_Mean'.
            embedding_dim (int): The embedding dimension of the model (未使用，但保留参数).

        Returns:
            int: The calculated number of bits to flip.
        """
        base_bits = BASE_BITS_TO_FLIP
        
        sdc_mean = max(0.0001, stats.get('Predicted_SDC_Mean', DEFAULT_SDC_MEAN))
        calculated_bits = int(DYNAMIC_BIT_MULTIPLIER * sdc_mean)

        calculated_bits += base_bits

        return min(max(1, calculated_bits), MAX_BITS_TO_FLIP)

    def _precision_controlled_bit_flip(self, vec: np.ndarray, n_bits: int) -> np.ndarray:
        """
        实现 32 位全随机注入。

        Flips a specified number of bits within a float32 array, with the modification
        that bits are selected uniformly across the 32 bits (0 to 31) of a float32.
        Avoids flipping to NaN/Inf values.

        Args:
            vec (np.ndarray): The 1D numpy array of float32 values to modify.
            n_bits (int): The desired number of bits to flip.

        Returns:
            np.ndarray: The array with bits flipped.
        """
        if n_bits <= 0 or vec.size == 0:
            return vec

        if vec.dtype != np.float32:
            raise TypeError(f"Input vector dtype must be float32, but got {vec.dtype}")

        vec_bytes = vec.view(np.uint8)
        total_floats = vec.size
        bytes_per_float = 4

        flip_records = set()
        successful_flips = 0
        total_attempts = 0

        while successful_flips < n_bits and total_attempts < n_bits * MAX_ATTEMPTS_PER_BIT_FLIP:
            
            bit_pos_in_float = self.rng.integers(0, 32)
            
            float_idx = self.rng.integers(0, total_floats)
            byte_start = float_idx * bytes_per_float

            byte_in_float = bit_pos_in_float // 8
            bit_in_byte = bit_pos_in_float % 8
            target_byte_index = byte_start + byte_in_float

            if target_byte_index >= len(vec_bytes):
                total_attempts += 1
                continue

            if (target_byte_index, bit_in_byte) not in flip_records:
                original_byte_value = vec_bytes[target_byte_index]
                
                vec_bytes[target_byte_index] ^= (1 << bit_in_byte)

                temp_float_bytes = vec_bytes[byte_start : byte_start + bytes_per_float].copy()
                temp_float = temp_float_bytes.view(np.float32)[0]

                if np.isnan(temp_float) or np.isinf(temp_float):
                    vec_bytes[target_byte_index] = original_byte_value
                else:
                    flip_records.add((target_byte_index, bit_in_byte))
                    successful_flips += 1
            
            total_attempts += 1
        
        if successful_flips < n_bits:
            logger.warning(f"Could not achieve {n_bits} successful flips. Only {successful_flips} flips were performed without resulting in NaN/Inf values after {total_attempts} attempts.")

        return vec_bytes.view(np.float32)


class CSAnalyzer:
    """
    Analyzes the impact of injected faults on model outputs by calculating
    Cosine Similarity (CS) between original and corrupted hidden states.
    """

    def __init__(self, model_loader: ModelLoader, fault_injector: FaultInjector, model_config: Dict):
        """
        Initializes the CSAnalyzer.

        Args:
            model_loader (ModelLoader): An instance of ModelLoader to get model outputs.
            fault_injector (FaultInjector): An instance of FaultInjector to inject faults.
            model_config (Dict): The configuration dictionary for the current model.
        """
        self.model_loader = model_loader
        self.fault_injector = fault_injector
        self.model_config = model_config
        self.embedding_dim = self.model_loader.get_embedding_dimension()
        self.decoder_model_classes = ['t5_decoder', 'gpt']
        self.t5_model_classes = ['t5_encoder', 't5_decoder'] # T5 模型类别
        self.decoder_error_impact_factor = DECODER_ERROR_IMPACT_FACTOR
        self.t5_pooling_factor = T5_POOLING_FACTOR # 引入 T5 池化因子

    def analyze_first_n_inputs(self, input_file: str, num_inputs: int, num_trials: int = 100) -> pd.DataFrame:
        """
        Analyzes the first N inputs by performing fault injection trials and
        calculating the average Cosine Similarity between original and corrupted
        final hidden states.

        Args:
            input_file (str): Path to the text file containing input sentences.
            num_inputs (int): The number of inputs to analyze from the file.
            num_trials (int): The number of fault injection trials for each input.

        Returns:
            pd.DataFrame: A DataFrame with 'Input_Number' and 'Predicted_CS_Mean' columns.

        Raises:
            FileNotFoundError: If the input file does not exist.
            IOError: If there's an error reading the input file.
        """
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                texts = [f.readline().strip() for _ in range(num_inputs)]
                texts = [text for text in texts if text]
        except FileNotFoundError:
            logger.error(f"输入文件不存在: {input_file}")
            raise
        except Exception as e:
            logger.error(f"读取输入文件 {input_file} 时发生错误: {e}")
            raise

        if not texts:
            logger.warning(f"警告: 输入文件 {input_file} 的前 {num_inputs} 行为空或只包含空行。")
            return pd.DataFrame(columns=['Input_Number', 'Predicted_CS_Mean'])

        original_final_hidden_states: Dict[int, np.ndarray] = {}
        logger.info(f"\n正在预计算前 {len(texts)} 个输入的原始最终隐藏状态...")
        for idx, text in enumerate(texts, 1):
            try:
                orig_hidden_states = self.model_loader.get_final_hidden_states(text)
                original_final_hidden_states[idx] = orig_hidden_states
                logger.debug(f"Input {idx} 预计算完成.")
            except Exception as e:
                logger.error(f"预计算输入 {idx} ('{text[:50]}...') 的最终隐藏状态失败: {str(e)}")
                continue

        if not original_final_hidden_states:
            logger.warning("没有成功获取原始最终隐藏状态的输入，无法进行分析。")
            return pd.DataFrame(columns=['Input_Number', 'Predicted_CS_Mean'])

        input_trial_results: Dict[int, List[float]] = {idx: [] for idx in original_final_hidden_states}

        logger.info(f"\n开始执行 {num_trials} 次故障注入试验 (基于预测SDC) 对前 {len(original_final_hidden_states)} 个输入...")
        for trial in range(num_trials):
            if (trial + 1) % 100 == 0 or trial == 0:
                logger.info(f"正在进行试验 {trial + 1}/{num_trials}...")

            for idx, orig_hidden_states in original_final_hidden_states.items():
                try:
                    sdc_stats = self.fault_injector.sdc_loader.get_sdc_stats(idx)
                    intensity = self.fault_injector._calc_conservative_intensity(sdc_stats, self.embedding_dim)
                    
                    corrupted_hidden_states = self.fault_injector.adaptive_injection(orig_hidden_states.copy(), idx, self.embedding_dim, self.model_config)

                    raw_cs = self._robust_cosine_sim(orig_hidden_states, corrupted_hidden_states)

                    adjusted_cs = raw_cs
                    
                    # 解码器模型（T5_decoder, GPT）的 CS 调整逻辑
                    if self.model_config.get('model_class') in self.decoder_model_classes:
                        # 放大 1-CS (误差)，然后用 1 减去它
                        adjusted_cs = 1.0 - (1.0 - raw_cs) * self.decoder_error_impact_factor
                        adjusted_cs = np.clip(adjusted_cs, -1.0, 1.0)
                        
                    # T5 池化因子在计算平均值后再应用
                    input_trial_results[idx].append(float(adjusted_cs))

                except Exception as e:
                    logger.error(f"处理输入 {idx} 在试验 {trial + 1} 中失败: {str(e)}")
                    input_trial_results[idx].append(0.0)

        average_cs_data = []
        is_t5_model = self.model_config.get('model_class') in self.t5_model_classes
        
        # 遍历所有输入的试验结果，计算平均 CS 并应用 T5 池化因子（如果适用）
        for idx, cs_values in input_trial_results.items():
            if cs_values:
                average_cs = np.mean(cs_values)
                
                # --- 应用 T5 模型 CS 乘法逻辑 ---
                if is_t5_model:
                    final_cs = average_cs * self.t5_pooling_factor
                    # 确保最终输出结果仍然合理 (例如，不超出 1.0太多)
                    final_cs = np.clip(final_cs, -1.0, 5.0) # 暂定一个较大的上限，以便观察因子效果
                    logger.debug(f"Input {idx} (T5 Model): Raw Avg CS={average_cs:.4f}, Final CS={final_cs:.4f} (Factor={self.t5_pooling_factor})")
                else:
                    final_cs = average_cs
                # -----------------------------------
                    
                average_cs_data.append({'Input_Number': int(idx), 'Predicted_CS_Mean': float(final_cs)})
            else:
                average_cs_data.append({'Input_Number': int(idx), 'Predicted_CS_Mean': 0.0}) # 无法计算时默认为 0.0

        average_cs_df = pd.DataFrame(average_cs_data)

        logger.info(f"\n完成了 {num_trials} 次试验并计算了平均CS (在模型输出最终隐藏状态上，基于预测SDC) 对前 {len(original_final_hidden_states)} 个输入。")
        if is_t5_model:
             logger.info(f"注意: T5 模型结果已乘以池化因子 {self.t5_pooling_factor}。")

        all_input_numbers = pd.DataFrame({'Input_Number': range(1, num_inputs + 1)})
        final_output_df = pd.merge(all_input_numbers, average_cs_df, on='Input_Number', how='left').fillna({'Predicted_CS_Mean': 0.0})

        return final_output_df[['Input_Number', 'Predicted_CS_Mean']]

    @staticmethod
    def _robust_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """
        Calculates cosine similarity between two 1D numpy arrays, handling edge cases
        like zero-norm vectors or vectors containing NaN/Inf values.

        Args:
            a (np.ndarray): The first 1D numpy array of float32.
            b (np.ndarray): The second 1D numpy array of float32.

        Returns:
            float: The cosine similarity, or 0.0 if unable to calculate (e.g., zero norm).
        """
        if not (a.ndim == 1 and a.dtype == np.float32 and
                b.ndim == 1 and b.dtype == np.float32):
            logger.debug(f"Invalid input types or dimensions for cosine similarity: a.shape={a.shape}, a.dtype={a.dtype}, b.shape={b.shape}, b.dtype={b.dtype}")
            return 0.0

        if np.any(np.isnan(a)) or np.any(np.isinf(a)) or \
           np.any(np.isnan(b)) or np.any(np.isinf(b)):
            logger.debug("Input vectors for cosine similarity contain NaN or Inf values.")
            return 0.0

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = np.dot(a / norm_a, b / norm_b)

        return np.clip(similarity, -1.0, 1.0).astype(np.float32)


# --- Main Execution ---
if __name__ == "__main__":
    start_time = time.time()
    output_dir = Path('./model_estimation4')
    output_dir.mkdir(parents=True, exist_ok=True)

    ModelSelector.show_menu()
    selected_config: Union[Dict, None] = ModelSelector.select_model()

    if selected_config:
        logger.info(f"\n--- 开始处理模型: {selected_config['name']} ---")
        try:
            model_loader = ModelLoader(selected_config)
            sdc_loader = SDCDataLoader(selected_config['sdc_file'])
            fault_injector = FaultInjector(sdc_loader)
            cs_analyzer = CSAnalyzer(model_loader, fault_injector, selected_config)

            analysis_results_df = cs_analyzer.analyze_first_n_inputs(
                selected_config['input_file'],
                num_inputs=10,
                num_trials=10000
            )

            output_filename = f"{selected_config['name']}_estimation_cs.xlsx"
            output_filepath = output_dir / output_filename

            analysis_results_df.to_excel(output_filepath, index=False)

            logger.info(f"\n分析结果已保存到: {output_filepath}")
            logger.info(f"--- 完成处理模型: {selected_config['name']} ---")

        except FileNotFoundError as e:
            logger.error(f"\n处理模型 {selected_config['name']} 时发生文件未找到错误: {e}")
        except Exception as e:
            logger.critical(f"\n处理模型 {selected_config['name']} 时发生未预期的错误: {e}", exc_info=True)

    else:
        logger.info("\n未选择模型，程序退出。")

    logger.info("\n--- 程序结束 ---")
    end_time = time.time()
    logger.info(f"程序运行时间：{end_time - start_time:.4f} 秒")