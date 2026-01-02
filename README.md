# LLM-IARE

**LLM-IARE: An Input-Aware Resilience Estimation Methodology for Large Language Models under Hardware Transient Faults**

This repository provides the reference implementation of **LLM-IARE**, a fast and input-aware resilience estimation framework for evaluating the impact of hardware transient faults on large language models (LLMs).

## Overview

Large Language Models (LLMs) are increasingly deployed in safety-critical applications, where resilience to hardware transient faults (e.g., bit flips) is essential. Traditional fault injection (FI) approaches are accurate but extremely time-consuming, making them impractical for large-scale LLM evaluation.

**LLM-IARE** addresses this challenge by combining:
- Lightweight static analysis,
- One-time dynamic execution with input-aware attention profiling, and
- Multi-level analytical modeling,

to efficiently estimate resilience metrics such as **Silent Data Corruption (SDC) rates** and **output semantic degradation**.

## Key Features

- Input-aware resilience estimation for LLMs
- Multi-level modeling (operation, module, and layer)
- Fast evaluation without massive fault injections
- Supports representative LLMs (e.g., GPT-2, T5, RoBERTa, BERT variants, Qwen2.5)

## Status

🚧 Code is under active cleanup and organization.  
🚧 A complete, reproducible version will be released after paper acceptance.

## License

This project is released under the MIT License.
