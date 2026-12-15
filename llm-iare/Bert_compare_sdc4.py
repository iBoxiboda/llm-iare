import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import griddata

# ======================
# Matplotlib Font Settings
# ======================
# Set font to Times New Roman (or a similar serif font).
# Note: 'Times New Roman' must be installed on your system for this to work.
# Matplotlib will fall back to other serif fonts if it's not found.
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']

# Set a base font size for all text (like axis labels, legend text).
# Tick numbers will be adjusted relative to this base size.
base_font_size = 12
plt.rcParams['font.size'] = base_font_size


# ======================
# 数据加载与预处理模块
# ======================
def validate_filename(filename, file_type):
    """
    Validate the filename against the expected pattern.
    Expected pattern: Bert_{small|medium|base}_{ascii|fc|mlm|rand|sr}_{QA|Fill_mask}_{estimation|real}_sdc.xlsx
    """
    pattern = r"^Bert_(small|medium|base)_(ascii|fc|mlm|rand|sr)_(QA|Fill_mask)_(estimation|real)_sdc\.xlsx$"
    return re.match(pattern, filename) is not None


def load_filtered_data(root_dir, file_type):
    """
    Load and filter dataframes from .xlsx files in the specified directory.
    """
    valid_data = []
    print(f"Searching for {file_type} files in: {root_dir}")

    if not root_dir.exists():
        print(f"Error: Directory '{root_dir}' does not exist.")
        return None

    found_files = list(root_dir.glob("*.xlsx"))
    if not found_files:
        print(f"No .xlsx files found in '{root_dir}'.")
        return None

    for file in found_files:
        if not validate_filename(file.name, file_type):
            print(f"Skipping {file.name}: Does not match expected filename pattern for {file_type}.")
            continue

        try:
            parts = file.stem.split("_")
            scale = parts[1]
            pretrain = parts[2]
            task = parts[3].replace("_", " ")

            df = pd.read_excel(file)
            required_col = 'Predicted_SDC_Mean' if file_type == 'estimation' else 'Real_SDC_Mean'

            if required_col not in df.columns:
                print(f"Skipping {file.name}: Missing required column '{required_col}'.")
                continue
            if 'Input_Number' not in df.columns:
                print(f"Skipping {file.name}: Missing required column 'Input_Number'.")
                continue
            if len(df) != 5:  # Assuming exactly 5 input numbers (1-5)
                print(f"Skipping {file.name}: Expected 5 rows, but found {len(df)}.")
                continue

            df['Scale'] = scale.capitalize()
            df['Pretrain'] = pretrain.upper()
            df['Task'] = task
            valid_data.append(df[['Scale', 'Pretrain', 'Task', 'Input_Number', required_col]])
            print(f"Successfully processed {file.name}")

        except Exception as e:
            print(f"Error processing {file.name}: {str(e)}")

    if not valid_data:
        print(f"No valid data frames could be loaded for {file_type} from '{root_dir}'.")
        return None
    return pd.concat(valid_data)


# ======================
# 3D 可视化模块
# ======================
def plot_3d_mae_surface(df, value_col_pred='Predicted', value_col_actual='Actual', save_path='3d_sdc_mae_plot.pdf'):
    """
    Generates and saves a 3D surface plot of Mean Absolute Error (MAE)
    based on Pretrain Objective (X) and Finetune Task & Model Scale (Y).
    """
    # Define the new X and Y axis categories
    pretrain_objectives = sorted(df['Pretrain'].unique()) # X-axis
    finetune_model_combinations = sorted((df['Task'] + '_' + df['Scale']).unique()) # Y-axis

    # Create mappings for numerical codes
    pretrain_map = {obj: i for i, obj in enumerate(pretrain_objectives)}
    finetune_model_map = {comb: i for i, comb in enumerate(finetune_model_combinations)}

    # Aggregate data to get the average SDC values for each (Pretrain, Task_Scale) combination
    df_aggregated = df.groupby(['Pretrain', 'Task', 'Scale']).agg(
        Predicted_Mean=(value_col_pred, 'mean'),
        Actual_Mean=(value_col_actual, 'mean')
    ).reset_index()

    # Create the combined 'Task_Scale' column for Y-axis mapping
    df_aggregated['Task_Scale'] = df_aggregated['Task'] + '_' + df_aggregated['Scale']

    # Map the new X and Y axes to numerical codes
    df_aggregated['Pretrain_Code'] = df_aggregated['Pretrain'].map(pretrain_map)
    df_aggregated['Task_Scale_Code'] = df_aggregated['Task_Scale'].map(finetune_model_map)

    # Calculate MAE for each aggregated point
    x_scatter = df_aggregated['Pretrain_Code'].values
    y_scatter = df_aggregated['Task_Scale_Code'].values
    z_mae_scatter = np.abs(df_aggregated['Actual_Mean'].values - df_aggregated['Predicted_Mean'].values)

    print("\n--- Data Points for 3D MAE Plot ---")
    for i in range(len(df_aggregated)):
        pretrain = df_aggregated.loc[i, 'Pretrain']
        task_scale = df_aggregated.loc[i, 'Task_Scale']
        mae_value = z_mae_scatter[i]
        print(f"Point {i+1}:")
        print(f"  Pretrain Objective: {pretrain} (X-axis code: {x_scatter[i]})")
        print(f"  Finetune Task & Model Scale: {task_scale} (Y-axis code: {y_scatter[i]})")
        print(f"  Mean Absolute Error (Z-value): {mae_value:.4f}\n")
    print("-----------------------------\n")

    # Create meshgrid for the surface plot
    xi = np.linspace(min(x_scatter), max(x_scatter), 100)
    yi = np.linspace(min(y_scatter), max(y_scatter), 100)
    XI, YI = np.meshgrid(xi, yi)

    # Interpolate the scattered MAE data onto the regular grid
    ZI_mae = griddata((x_scatter, y_scatter), z_mae_scatter, (XI, YI), method='linear')

    # --- 修改点 1: 增加 figsize 的宽度 (20, 10) ---
    fig = plt.figure(figsize=(12, 10)) 
    # ---------------------------------------------
    ax = fig.add_subplot(111, projection='3d')

    # Plot the MAE Surface with transparency
    surf_mae = ax.plot_surface(XI, YI, ZI_mae, cmap=cm.viridis, alpha=0.4,
                               linewidth=0, antialiased=False)

    # Plot the individual (aggregated) MAE data points
    scatter = ax.scatter(x_scatter, y_scatter, z_mae_scatter, c=z_mae_scatter, cmap=cm.viridis, s=50, zorder=10)

    # Create a new axes for the colorbar, specifying its position [left, bottom, width, height]
    # --- 修改点 2: 调整颜色条位置 (left 增加到 0.85，以适应更宽的图) ---
    cbar_ax = fig.add_axes([0.85, 0.2, 0.03, 0.5]) 
    # ---------------------------------------------
    cbar = fig.colorbar(scatter, cax=cbar_ax, label='Mean Absolute Error (MAE) in SDC rate')

    # Set color bar tick label font size
    cbar.ax.tick_params(labelsize=plt.rcParams['font.size'] + 4)

    # Set color bar label font size
    cbar.set_label('Mean Absolute Error (MAE) in SDC rate', fontsize=plt.rcParams['font.size'] + 4)
    
    # Set Z-axis limits based on the MAE values
    z_mae_max = np.nanmax(ZI_mae) if not np.all(np.isnan(ZI_mae)) else 0
    ax.set_zlim(0, z_mae_max * 1.2 if z_mae_max > 0 else 1) 

    # Remove grid lines
    ax.grid(False)

    # Set the pane facecolor to a light gray
    ax.xaxis.pane.set_facecolor((0.95, 0.95, 0.95, 0.5))
    ax.yaxis.pane.set_facecolor((0.95, 0.95, 0.95, 0.5))
    ax.zaxis.pane.set_facecolor((0.95, 0.95, 0.95, 0.5))

    # Set bounding box edge colors
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')

    # Set X-axis ticks and labels
    x_tick_positions = list(pretrain_map.values())
    x_tick_labels = list(pretrain_map.keys())
    ax.set_xticks(x_tick_positions)
    ax.set_xticklabels(x_tick_labels, rotation=0, ha='center')

    # Set Y-axis ticks and labels
    y_tick_positions = list(finetune_model_map.values())
    y_tick_labels = list(finetune_model_map.keys())
    ax.set_yticks(y_tick_positions)
    ax.set_yticklabels(y_tick_labels, rotation=0, ha='right', va='center') 

    # 使用 tick_params 统一设置所有轴的刻度字号
    tick_label_font_size_increase = 4
    label_font_size = plt.rcParams['font.size'] + tick_label_font_size_increase
    
    # 统一设置 X, Y, Z 轴刻度标签的字体大小
    ax.tick_params(axis='both', which='major', labelsize=label_font_size)
    
    # Z 轴单独处理：只设置 padding
    for tick in ax.zaxis.get_major_ticks():
        # Adjust the padding of Z-axis tick labels
        tick.set_pad(15) 
    

    # Adjusted azim to make Z-axis appear on the left
    ax.view_init(elev=25, azim=-120)

    try:
        # Save the figure as PDF
        plt.savefig(save_path, bbox_inches='tight', dpi=300) 
        print(f"Plot saved successfully to {save_path}")
    except Exception as e:
        print(f"Error saving plot to PDF: {e}")
    finally:
        plt.close(fig) # Close the figure to free up memory


# ======================
# 主流程
# ======================
base_dir = Path('./')
est_dir = base_dir / 'model_estimation4'
real_dir = base_dir / 'model_realvalue'
output_dir = base_dir / 'model_compare4'

print("Loading estimation data...")
est_df = load_filtered_data(est_dir, 'estimation')
print("Loading real value data...")
real_df = load_filtered_data(real_dir, 'real')

if est_df is None or real_df is None:
    print("Failed to load required data files. Please check the directory paths and file naming conventions.")
    exit()

merged_df = pd.merge(
    est_df.rename(columns={'Predicted_SDC_Mean': 'Predicted'}),
    real_df.rename(columns={'Real_SDC_Mean': 'Actual'}),
    on=['Scale', 'Pretrain', 'Task', 'Input_Number'],
    how='inner'
)

print("\nMerged Data Head (before plotting aggregation):")
print(merged_df.head())

# Call the MAE plotting function
output_dir.mkdir(parents=True, exist_ok=True)
plot_3d_mae_surface(
    merged_df.copy(),
    value_col_pred='Predicted',
    value_col_actual='Actual',
    save_path=output_dir / '3d_sdc_mae_plot.pdf',
)
