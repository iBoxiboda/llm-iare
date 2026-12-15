#!/usr/usr/bin/env python3
"""
Usage examples:
# 仅 BO（no grid）
python3 bayes_opt_fine.py --bo --n_calls 40 --random_starts 10

# 先网格（步长0.01），再用前20个点做 BO warm-start
python3 bayes_opt_fine.py --grid --grid_step 0.01 --grid_topk 20 --force-grid --bo --n_calls 40 --random_starts 10

# 如果网格组合很多，强制运行（小心）
python3 bayes_opt_fine.py --grid --grid_step 0.01 --force-grid --bo
"""
import argparse
import itertools
import subprocess
import os
import uuid
import tempfile
import time
import math
import csv

import numpy as np
import pandas as pd

try:
    from skopt import gp_minimize
    from skopt.space import Real
except Exception as e:
    raise SystemExit("请先安装 scikit-optimize: pip install scikit-optimize\n错误: " + str(e))


# ---------- Configuration defaults ----------
DEFAULT_BOUNDS = {
    "residual": (0.68, 0.72),
    "layernorm_default": (0.59, 0.62),
    "layernorm_t5": (0.88, 0.92),
    "ffn_scale": (1.38, 1.42),
    "depth_factor": (0.024, 0.027),
    # 🌟 新增 RTD 效应的默认边界
    "rtd_effect": (0.68, 0.72)
}

MODELS = ["PubMedBert", "CodeBert", "Roberta", "T5encoder", "T5decoder", "GPT2"]
# For speed you may set a smaller proxy list when running BO:
PROXY_MODELS = MODELS  # change to e.g. ["Roberta","T5encoder"] to speed up

PYTHON_PREDICTOR = "sdc_predictor.py"
COMPARE_SCRIPT = "compare_and_filter.py"
OUTPUT_DIR = "./model_estimation4test/"

# ❗ 新增：用于记录所有评估结果的永久日志文件
PERMANENT_LOG_FILE = "optimization_full_log.csv"

# Safety: max grid combos before requiring --force-grid
GRID_COMBO_LIMIT = 3000

# ---------- Helpers ----------
def float_to_tag(v):
    s = f"{v:.6f}"
    s = s.rstrip('0').rstrip('.') if '.' in s else s
    s = s.replace('-', 'n').replace('.', 'p')
    return s

def make_param_tag(vals):
    # 🌟 修改：现在接收 6 个参数：r, lnd, lnt, ffn, df, rtd
    if len(vals) != 6:
        raise ValueError(f"Expected 6 parameters, got {len(vals)}")
        
    r, lnd, lnt, ffn, df, rtd = vals
    # 🌟 修改：添加 rtd 标签
    return f"r{float_to_tag(r)}_ld{float_to_tag(lnd)}_lt{float_to_tag(lnt)}_ffn{float_to_tag(ffn)}_df{float_to_tag(df)}_rtd{float_to_tag(rtd)}"

# ❗ 新增：永久日志记录辅助函数
def log_permanent_result(vals, alre):
    """将参数组合和 ALRE 结果追加到永久日志文件。"""
    file_exists = os.path.exists(PERMANENT_LOG_FILE)
    try:
        with open(PERMANENT_LOG_FILE, "a", newline='') as f:
            writer = csv.writer(f)
            # 🌟 修改 CSV 头部
            if not file_exists:
                writer.writerow([
                    "residual","layernorm_default","layernorm_t5","ffn_scale",
                    "depth_factor","rtd_effect","ALRE"
                ])
            
            # 写入本次结果 (vals 包含 6 个参数)
            writer.writerow([*vals, alre])
    except Exception as e:
        print(f"[LOG ERROR] 无法写入永久日志文件 {PERMANENT_LOG_FILE}: {e}")

def run_predictor_for_models(vals, models, timeout_per_model=300):
    # vals 现在是 6 个参数
    if len(vals) != 6:
        raise ValueError("run_predictor_for_models expected 6 values.")
        
    r, lnd, lnt, ffn, df, rtd = vals
    
    param_tag = make_param_tag(vals)
    success_any = False
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    exact_param_tag = None
    
    # 步骤1: 运行第一个模型获取精确标签
    if models:
        first_model = models[0]
        print(f"    [DEBUG] 运行第一个模型 ({first_model}) 获取精确标签...")
        cmd = [
            "python3", PYTHON_PREDICTOR,
            "--residual", f"{r}",
            "--layernorm_default", f"{lnd}",
            "--layernorm_t5", f"{lnt}", 
            "--ffn_scale", f"{ffn}",
            "--depth_factor", f"{df}",
            "--rtd_effect", f"{rtd}", # 🌟 新增 RTD 参数
            "--model_name", first_model
        ]
        
        try:
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_per_model, text=True)
            output = result.stdout
            
            # 从输出中提取 COMPLETED_TAG（模仿bash的grep和sed）
            for line in output.split('\n'):
                if "COMPLETED_TAG:" in line:
                    exact_param_tag = line.split("COMPLETED_TAG:")[1].strip()
                    break
            
            if exact_param_tag:
                print(f"    [DEBUG] 获取到精确标签: {exact_param_tag}")
            else:
                print(f"    [DEBUG] 未找到COMPLETED_TAG，使用生成标签: {param_tag}")
                exact_param_tag = param_tag
                
        except Exception as e:
            print(f"    [DEBUG] 第一个模型失败: {e}")
            exact_param_tag = param_tag  # 回退
    
    # 如果没有获取到精确标签，使用生成的标签
    if not exact_param_tag:
        exact_param_tag = param_tag
    
    # 步骤2: 运行剩余模型
    remaining_models = models[1:] if len(models) > 1 else []
    for model in remaining_models:
        cmd = [
            "python3", PYTHON_PREDICTOR,
            "--residual", f"{r}",
            "--layernorm_default", f"{lnd}",
            "--layernorm_t5", f"{lnt}",
            "--ffn_scale", f"{ffn}", 
            "--depth_factor", f"{df}",
            "--rtd_effect", f"{rtd}", # 🌟 新增 RTD 参数
            "--model_name", model
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_per_model)
        except Exception as e:
            print(f"    [DEBUG] 模型 {model} 失败: {e}")
    
    # 步骤3: 使用精确标签检查文件
    for model in models:
        # 使用精确标签而不是生成的标签
        pred_file = os.path.join(OUTPUT_DIR, f"{model}_estimation_sdc_{exact_param_tag}.xlsx")
        if os.path.exists(pred_file):
            success_any = True
        else:
            print(f"    [DEBUG] ✗ 未找到文件: {pred_file}")
    
    return success_any, exact_param_tag  # 返回精确标签供后续使用

def run_compare_and_get_alre(param_tag, tmp_log_dir, timeout=60):
    # 此函数保持原样，用于 ALRE 的临时提取
    tmp_log = os.path.join(tmp_log_dir, f"tmp_log_{uuid.uuid4().hex}.csv")
    
    # compare 脚本现在预期 rtd 参数在 param_tag 中
    cmd = ["python3", COMPARE_SCRIPT, "--param_tag", param_tag, "--output_dir", OUTPUT_DIR, "--log_file", tmp_log]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.CalledProcessError as e:
        # print(f"[compare] non-zero exit. stderr excerpt:\n{e.stderr.decode()[:200]}")
        pass # 允许非零退出，因为 compare 脚本在 ALRE 为 NaN 时会退出 1
    except Exception as e:
        print("[compare] invoke error:", e)

    alre = None
    if os.path.exists(tmp_log):
        try:
            df = pd.read_csv(tmp_log)
            # last non-null ALRE
            if "ALRE" in df.columns:
                last = df["ALRE"].dropna().values
                if len(last) > 0:
                    alre = float(last[-1])
        except Exception as e:
            print("[compare] read tmp_log failed:", e)
        finally:
            try:
                os.remove(tmp_log)
            except:
                pass
    return alre

def evaluate_params(vals, models_for_eval, tmp_log_dir, timeout_predict=300):
    param_tag = make_param_tag(vals)
    print(f"[EVAL] {param_tag}")

    ok, exact_tag = run_predictor_for_models(vals, models_for_eval, timeout_predict)
    if not ok:
        # 记录惩罚值
        log_permanent_result(vals, 1e3) 
        print("  No predictor output found for any model -> returning penalty")
        return 1e3

    # 使用精确标签运行compare脚本，通过临时文件获取 ALRE
    alre = run_compare_and_get_alre(exact_tag, tmp_log_dir)
    
    if alre is None or math.isnan(alre):
        # 记录惩罚值
        log_permanent_result(vals, 1e3) 
        print("  ALRE not found or NaN -> returning penalty")
        return 1e3
    
    # ❗ 新增：成功获取 ALRE 后，追加到永久日志
    log_permanent_result(vals, alre) 
    
    print(f"  ALRE = {alre:.6f}")
    return alre

# ---------- Grid generation ----------
def generate_grid(bounds, steps):
    arrays = []
    # 🌟 修改：新增 rtd_effect
    keys = ["residual", "layernorm_default", "layernorm_t5", "ffn_scale", "depth_factor", "rtd_effect"]
    for k in keys:
        lo, hi = bounds[k]
        step = steps[k]
        # inclusive range: use np.arange with rounding guard
        vals = np.arange(lo, hi + 1e-12, step)
        vals = np.round(vals, 6)
        arrays.append(vals.tolist())
    combos = list(itertools.product(*arrays))
    return combos

# ---------- Main flow ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true", help="先做离散网格扫描（可选）")
    parser.add_argument("--grid_step", type=float, default=0.01, help="网格步长（用于所有维度的默认步长，或指定各维）")
    # 🌟 修改：grid_steps 预期 6 个值
    parser.add_argument("--grid_steps", type=str, default="", help="按逗号指定每个参数步长：res,lnd,lnt,ffn,df,rtd (e.g. 0.01,0.005,0.01,0.01,0.0025,0.05)")
    parser.add_argument("--force-grid", action="store_true", help="即使组合数大也强制运行网格")
    parser.add_argument("--grid_topk", type=int, default=20, help="如果同时做 BO，取 grid 最好 top-k 作为 warm-start")
    parser.add_argument("--bo", action="store_true", help="执行贝叶斯优化（gp_minimize）")
    parser.add_argument("--n_calls", type=int, default=40)
    parser.add_argument("--random_starts", type=int, default=10)
    parser.add_argument("--proxy_models", type=str, default=",".join(PROXY_MODELS),
                        help="用于 BO 的模型（逗号分隔），默认使用全部 MODELS")
    parser.add_argument("--no_parallel_predict", action="store_true", help="禁用 predictor 的并行化（目前 predictor 是顺序运行）")
    args = parser.parse_args()

    # bounds from your final finer intervals (use your values)
    bounds = {
        "residual": DEFAULT_BOUNDS["residual"],
        "layernorm_default": DEFAULT_BOUNDS["layernorm_default"],
        "layernorm_t5": DEFAULT_BOUNDS["layernorm_t5"],
        "ffn_scale": DEFAULT_BOUNDS["ffn_scale"],
        "depth_factor": DEFAULT_BOUNDS["depth_factor"],
        "rtd_effect": DEFAULT_BOUNDS["rtd_effect"] # 🌟 新增 rtd_effect
    }

    # grid step parsing
    if args.grid_steps:
        parts = args.grid_steps.split(",")
        # 🌟 修改：现在预期 6 个值
        assert len(parts) == 6, "grid_steps 需为 6 个逗号分隔值 (res, lnd, lnt, ffn, df, rtd)"
        steps = {
            "residual": float(parts[0]),
            "layernorm_default": float(parts[1]),
            "layernorm_t5": float(parts[2]),
            "ffn_scale": float(parts[3]),
            "depth_factor": float(parts[4]),
            "rtd_effect": float(parts[5]) # 🌟 新增 rtd_effect 步长
        }
    else:
        steps = {k: args.grid_step for k in bounds.keys()}

    # prepare proxy models for BO
    proxy_models = [m.strip() for m in args.proxy_models.split(",") if m.strip()]
    if len(proxy_models) == 0:
        proxy_models = PROXY_MODELS

    # 保持 tmpdir 的创建，因为 evaluate_params 仍然需要它
    tmpdir = tempfile.mkdtemp(prefix="bo_tmp_")
    print("Temporary dir for compare logs:", tmpdir)
    
    # ❗ 新增：在开始前清空永久日志文件，确保记录从头开始
    if os.path.exists(PERMANENT_LOG_FILE):
        print(f"清空旧的永久日志文件: {PERMANENT_LOG_FILE}")
        os.remove(PERMANENT_LOG_FILE)


    # ---------- Grid phase ----------
    grid_results_csv = "grid_results.csv"
    grid_candidates = []
    if args.grid:
        combos = generate_grid(bounds, steps)
        print(f"[GRID] total grid combos: {len(combos)}")
        if len(combos) > GRID_COMBO_LIMIT and not args.force_grid:
            print(f"[GRID] combos > {GRID_COMBO_LIMIT}. 若要强制运行请添加 --force-grid")
            # cleanup tmpdir before exit
            os.rmdir(tmpdir)
            return
            
        # 🌟 调整 CSV 头部以匹配 6 个参数
        header_keys = ["residual","layernorm_default","layernorm_t5","ffn_scale","depth_factor","rtd_effect","ALRE"]
        
        # Open results CSV
        with open(grid_results_csv, "w", newline='') as csvf:
            writer = csv.writer(csvf)
            writer.writerow(header_keys)
            idx = 0
            for vals in combos:
                idx += 1
                print(f"[GRID] {idx}/{len(combos)} : {vals}")
                # evaluate_params 会返回 ALRE，并同时将结果写入永久日志
                alre = evaluate_params(vals, MODELS, tmpdir)
                # 保持原样：手动写入 grid_results.csv
                writer.writerow([*vals, alre])
                grid_candidates.append((vals, alre))
        print(f"[GRID] done, grid results saved to -> {grid_results_csv}")
        print(f"所有评估结果已记录到 -> {PERMANENT_LOG_FILE}")


    # ---------- BO phase ----------
    if args.bo:
        # prepare warm start from grid if asked
        x0 = None; y0 = None
        if args.grid:
            # pick top-k by ALRE (smallest)
            sorted_grid = sorted([g for g in grid_candidates if g[1] is not None and not math.isnan(g[1])], key=lambda x: x[1])
            topk = sorted_grid[:args.grid_topk]
            if len(topk) > 0:
                x0 = [list(t[0]) for t in topk]
                y0 = [t[1] for t in topk]
                print(f"[BO] Using {len(x0)} grid points as warm-start.")
        
        # define skopt space (6 dimensions)
        space = [
            Real(bounds["residual"][0], bounds["residual"][1], name="residual"),
            Real(bounds["layernorm_default"][0], bounds["layernorm_default"][1], name="layernorm_default"),
            Real(bounds["layernorm_t5"][0], bounds["layernorm_t5"][1], name="layernorm_t5"),
            Real(bounds["ffn_scale"][0], bounds["ffn_scale"][1], name="ffn_scale"),
            Real(bounds["depth_factor"][0], bounds["depth_factor"][1], name="depth_factor"),
            Real(bounds["rtd_effect"][0], bounds["rtd_effect"][1], name="rtd_effect"), # 🌟 新增 rtd_effect 维度
        ]

        def objective(x):
            # 保持原样：传递 tmpdir
            return evaluate_params(x, proxy_models, tmpdir)

        print("[BO] Starting gp_minimize ...")
        res = gp_minimize(
            func=objective,
            dimensions=space,
            n_calls=args.n_calls,
            n_random_starts=args.random_starts,
            x0=x0, y0=y0,
            random_state=42,
            verbose=True
        )

        print("[BO] done. best score:", res.fun)
        print("[BO] best params:", res.x)
        
        # 🌟 关键修改：格式化输出结果，保留三位小数
        formatted_x = [f"{val:.3f}" for val in res.x]
        formatted_fun = f"{res.fun:.6f}" # ALRE 精度通常更高，保持六位小数

        # 修改：写入最终结果，包含 6 个参数
        header_keys = ["best_ALRE"] + ["residual","layernorm_default","layernorm_t5","ffn_scale","depth_factor","rtd_effect"]
        with open("bayes_best.csv","w",newline="") as f:
            wr = csv.writer(f)
            wr.writerow(header_keys)
            # 写入格式化后的结果
            wr.writerow([formatted_fun] + formatted_x)
    # cleanup
    try:
        os.rmdir(tmpdir)
    except:
        pass

if __name__ == "__main__":
    main()