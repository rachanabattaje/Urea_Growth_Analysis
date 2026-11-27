import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Global Typography & Style Configuration
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

STRAIN_NAMES = [
    'Bifidobacterium breve HMXZ004',
    'Bifidobacterium breve HMXZ004',
    'Bifidobacterium bifidum ECAM C038.08 D187',
    'Bifidobacterium bifidum ECAM C038.08 D186',
    'Bifidobacterium longum ECAM C038.08 D187',
    'Bifidobacterium longum HMXZ016',
    'Bifidobacterium pseudocatenulatum HMXZ024',
    'Bifidobacterium pseudocatenulatum HMXZ035'
]

UREA_CONCS = [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 3.0, 5.0, 10.0]
UREA_LABELS = [str(c) for c in UREA_CONCS]
X_INDICES = np.arange(len(UREA_CONCS))

# Custom Color Function
def get_urea_color(conc):
    if conc == 0:
        return 'black'          # Control: 0 mM urea
    elif 0.3 <= conc <= 0.9:
        return 'magenta'        # Physiological
    elif 1.2 <= conc <= 3.0:
        return 'silver'         # Formula values
    else:
        return 'green'          # Supraphysiological

CONC_COLORS = [get_urea_color(c) for c in UREA_CONCS]

# Plate Mapping
REPL_ROWS = ['B', 'C', 'D', 'E', 'F', 'G']  # 6 Replicates
CONC_COLS = list(range(2, 12))             # Cols 2–11 map to UREA_CONCS

ALL_ROWS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
ALL_COLS = list(range(1, 13))

BLANK_WELLS = [f"{r}{c}" for r in ALL_ROWS for c in ALL_COLS if r in ['A', 'H'] or c in [1, 12]]

# ==============================================================================
# HELPER: TIME CONVERSION (HH:MM:SS -> Decimal Hours)
# ==============================================================================
def parse_time_to_hours(val):
    if pd.isna(val):
        return 0.0
    
    if hasattr(val, 'hour'):
        return val.hour + (val.minute / 60.0) + (val.second / 3600.0)
        
    val_str = str(val).strip()
    parts = val_str.split(':')
    
    if len(parts) == 3:
        try:
            hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
            return hours + (minutes / 60.0) + (seconds / 3600.0)
        except ValueError:
            pass
            
    try:
        return float(val)
    except ValueError:
        return 0.0

# ==============================================================================
# STEP 1: BLANK TIME-SERIES DATA & EXCEL EXPORT
# ==============================================================================
def process_and_blank_timeseries(filepath):
    xls = pd.ExcelFile(filepath)
    blanked_sheets = {}

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)
        
        well_cols = [c for c in df.columns if str(c).lower() != 'time']
        valid_blank_wells = [w for w in BLANK_WELLS if w in well_cols]

        blank_means = df[valid_blank_wells].mean(axis=1)

        df_blanked = df.copy()
        for w_col in well_cols:
            df_blanked[w_col] = df_blanked[w_col] - blank_means

        blanked_sheets[str(sheet_name)] = df_blanked

    with pd.ExcelWriter('Blankeddata.xlsx') as writer:
        for sheet_name, df_b in blanked_sheets.items():
            df_b.to_excel(writer, sheet_name=str(sheet_name), index=False)

    return blanked_sheets

# ==============================================================================
# STEP 2: MULTI-PAGE PDF - GROWTH CURVES PER STRAIN
# ==============================================================================
def plot_growth_curves_pdf(blanked_data_dict, output_pdf="Growth_Curves_Per_Strain.pdf"):
    with PdfPages(output_pdf) as pdf:
        for sheet_idx, strain_name in enumerate(STRAIN_NAMES, start=1):
            sheet_key = str(sheet_idx)
            if sheet_key not in blanked_data_dict:
                continue

            df = blanked_data_dict[sheet_key]
            
            time_col = [c for c in df.columns if str(c).lower() == 'time'][0]
            time_hours = [parse_time_to_hours(t) for t in df[time_col].values]

            fig, axes = plt.subplots(2, 5, figsize=(18, 8), sharex=True, sharey=True)
            axes_flat = axes.flatten()

            for conc_idx, col_num in enumerate(CONC_COLS):
                ax = axes_flat[conc_idx]
                conc_val = UREA_CONCS[conc_idx]

                replicate_wells = [f"{row}{col_num}" for row in REPL_ROWS]
                
                for well in replicate_wells:
                    if well in df.columns:
                        ax.plot(time_hours, df[well].values, alpha=0.7, linewidth=1.2)

                ax.set_title(f"{conc_val} mM Urea", fontsize=10, fontweight='bold')
                ax.grid(True, linestyle=':', alpha=0.5)

            fig.supxlabel("Time (Hours)", fontsize=12, fontweight='bold')
            fig.supylabel("Blanked OD", fontsize=12, fontweight='bold')
            plt.suptitle(f"Growth Curves: {strain_name}", fontsize=14, fontweight='bold')
            plt.tight_layout()

            pdf.savefig(fig)
            plt.close()

# ==============================================================================
# STEPS 3 & 5: 8-PANEL COMPARISON PLOTS (WITHOUT LEGEND)
# ==============================================================================
def render_8panel_grid(strain_data_dict, y_label, title_text, output_filename, baseline_y=0.0, y_lim=None):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for idx, strain_name in enumerate(STRAIN_NAMES):
        ax = axes_flat[idx]
        sheet_key = str(idx + 1)

        if sheet_key in strain_data_dict:
            reps_matrix = strain_data_dict[sheet_key]
            mean_vals = np.mean(reps_matrix, axis=0)

            ax.axhline(baseline_y, color='lightgrey', linestyle=':', linewidth=1.2, zorder=1)

            for row_vals in reps_matrix:
                for x_i, val, col in zip(X_INDICES, row_vals, CONC_COLORS):
                    ax.scatter(x_i, val, color=col, alpha=0.6, s=25, zorder=2)

            for x_i, val, col in zip(X_INDICES, mean_vals, CONC_COLORS):
                ax.scatter(x_i, val, color=col, s=70, edgecolor='black', linewidth=0.8, zorder=3)

            ax.text(0.95, 0.92, strain_name, transform=ax.transAxes,
                    fontsize=9, fontweight='bold', fontstyle='italic',
                    ha='right', va='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

        ax.set_xticks(X_INDICES)
        ax.set_xticklabels(UREA_LABELS)
        if y_lim:
            ax.set_ylim(y_lim)

    fig.supxlabel("Urea Concentration (mM)", fontsize=12, fontweight='bold')
    fig.supylabel(y_label, fontsize=12, fontweight='bold')

    plt.suptitle(title_text, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300)
    plt.close()

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    blanked_ts = process_and_blank_timeseries("RawData.xlsx")

    plot_growth_curves_pdf(blanked_ts)

    # Step 3: Delta OD inside RawData (4-6h avg minus 0-10m avg)
    plot3_data = {}
    for sheet_key, df in blanked_ts.items():
        time_col = [c for c in df.columns if str(c).lower() == 'time'][0]
        df_sorted = df.copy()
        df_sorted['hours'] = [parse_time_to_hours(t) for t in df_sorted[time_col]]
        
        # Initial 0-10 min window
        initial_df = df_sorted[df_sorted['hours'] <= (10.0 / 60.0)]
        if len(initial_df) == 0:
            initial_df = df_sorted.iloc[:1]

        # 4-6 h window
        mid_df = df_sorted[(df_sorted['hours'] >= 4.0) & (df_sorted['hours'] <= 6.0)]
        if len(mid_df) == 0:
            mid_df = df_sorted.iloc[len(df_sorted)//2 : len(df_sorted)//2 + 2]

        reps_data = {r: [] for r in REPL_ROWS}
        for col_num in CONC_COLS:
            for r in REPL_ROWS:
                well_id = f"{r}{col_num}"
                od_init = initial_df[well_id].mean()
                od_mid = mid_df[well_id].mean()
                reps_data[r].append(od_mid - od_init)

        plot3_data[sheet_key] = np.array([reps_data[r] for r in REPL_ROWS])

    render_8panel_grid(
        plot3_data,
        y_label=r"$\Delta$ OD",
        title_text="Bifidobacterium Growth Response to Urea Concentration (5h Delta)",
        output_filename="Plot3_DeltaOD_TimeSeries.pdf",
        baseline_y=0.0,
        y_lim=(-0.006, 0.016)
    )

    # Step 5: Fold Change relative to 0 mM Urea (Control)
    plot5_fold_change = {}
    for sheet_key, delta_matrix in plot3_data.items():
        ctrl_mean = np.mean(delta_matrix[:, 0])
        
        if ctrl_mean == 0:
            ctrl_mean = 0.001

        fold_matrix = delta_matrix / ctrl_mean
        plot5_fold_change[sheet_key] = fold_matrix

    render_8panel_grid(
        plot5_fold_change,
        y_label="Fold Change Relative to 0 mM Control",
        title_text="Bifidobacterium Growth Fold Change Across Urea Concentrations",
        output_filename="Plot5_FoldChange_Relative_to_0mM.pdf",
        baseline_y=1.0,
        y_lim=(-10, 10)
    )

    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()