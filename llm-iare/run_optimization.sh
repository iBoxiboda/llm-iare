#!/bin/bash

# --- 1. 配置路径和文件 ---
PYTHON_SCRIPT="sdc_predictor.py"
COMPARE_SCRIPT="compare_and_filter.py"
# 确保日志文件名反映了这次实验包含了 RTD 参数
LOG_FILE="./optimization_log_ALRE_arch_rtd.csv"
OUTPUT_DIR="./model_estimation4test/"

# 清空旧日志文件
rm -f $LOG_FILE
echo "开始 SDC 架构因子和 RTD 参数优化... 结果将记录到 $LOG_FILE"

# --- 2. 定义参数空间 (增加 RTD) ---
RESIDUALS=(0.5 0.6 0.7)
LNDS=(0.6 0.7 0.8)
LNTS=(0.7 0.8 0.9)
FFNS=(1.2 1.3 1.4)
DFS=(0.015 0.020 0.025)

# 🌟 新增 RTD 效应参数空间
RTDS=(0.7 0.8 0.9)

MODELS=(
    "PubMedBert" "CodeBert" "Roberta" "T5encoder" 
    "T5decoder" "GPT2"
)

RUN_COUNT=0

# --- 3. 遍历参数组合 ---
for res in "${RESIDUALS[@]}"; do
    for lnd in "${LNDS[@]}"; do
        for lnt in "${LNTS[@]}"; do
            for ffn in "${FFNS[@]}"; do
                for df in "${DFS[@]}"; do
                    # 🌟 增加 RTD 嵌套循环
                    for rtd in "${RTDS[@]}"; do
                        
                        RUN_COUNT=$((RUN_COUNT + 1))
                        
                        echo -e "\n--- 运行 #$RUN_COUNT: res=${res}, lnd=${lnd}, lnt=${lnt}, ffn=${ffn}, df=${df}, rtd=${rtd} ---"
                        
                        # 预置一个变量用于捕获精确标签
                        EXACT_PARAM_TAG=""

                        # --- 3a. 运行 SDC 预测脚本 (针对所有模型) ---
                        
                        # 1. 运行第一个模型并捕获输出，获取精确标签
                        echo "  -> 运行第一个模型 (${MODELS[0]}) 以确定精确标签..."
                        PREDICTION_OUTPUT=$(python3 $PYTHON_SCRIPT \
                            --residual $res \
                            --layernorm_default $lnd \
                            --layernorm_t5 $lnt \
                            --ffn_scale $ffn \
                            --depth_factor $df \
                            --rtd_effect $rtd \
                            --model_name "${MODELS[0]}" 2>&1) # 2>&1 捕获 stdout 和 stderr
                            
                        # 从输出中提取精确的 COMPLETED_TAG
                        EXACT_PARAM_TAG=$(echo "$PREDICTION_OUTPUT" | grep "COMPLETED_TAG" | sed 's/COMPLETED_TAG://')
                        
                        if [ -z "$EXACT_PARAM_TAG" ]; then
                            echo "致命错误: 未能从第一个模型输出中获取精确标签。预测脚本可能失败。"
                            echo "完整的输出如下:"
                            echo "$PREDICTION_OUTPUT"
                            continue # 跳到下一个参数组合
                        fi
                        
                        echo "  -> 成功捕获精确标签: $EXACT_PARAM_TAG"
                        
                        # 2. 运行剩余的模型 (从索引 1 开始)
                        for model in "${MODELS[@]:1}"; do
                            # 只打印信息，不捕获输出，避免覆盖 EXACT_PARAM_TAG
                            echo "  -> 运行剩余模型 ($model)..."
                            python3 $PYTHON_SCRIPT \
                                --residual $res \
                                --layernorm_default $lnd \
                                --layernorm_t5 $lnt \
                                --ffn_scale $ffn \
                                --depth_factor $df \
                                --rtd_effect $rtd \
                                --model_name "$model" > /dev/null 2>&1
                                
                            if [ $? -ne 0 ]; then
                                echo "警告: 预测 $model 失败"
                            fi
                        done


                        # --- 3b. 运行对比和筛选脚本 (计算所有模型的平均 ALRE) ---
                        echo "  -> 计算 ALRE..."
                        python3 $COMPARE_SCRIPT --param_tag "$EXACT_PARAM_TAG" --output_dir $OUTPUT_DIR --log_file $LOG_FILE

                        if [ $? -ne 0 ]; then
                            echo "ALRE 计算失败或结果无效: $EXACT_PARAM_TAG"
                        fi
                    # 🌟 RTD 循环结束
                    done
                done
            done
        done
    done
done

echo -e "\n=========================================="
echo "所有参数组合运行完毕。总运行次数: $RUN_COUNT"

# --- 4. 找到最优解 ---
echo "--- 最佳参数组合 (最小 ALRE) ---"
if [ -f $LOG_FILE ]; then
    # 跳过 CSV 头部，按 ALRE 排序，取最小的 ALRE 组合
    tail -n +2 "$LOG_FILE" | sort -t ',' -g -k 1 | head -n 1
else
    echo "未找到日志文件: $LOG_FILE"
fi
echo "=========================================="