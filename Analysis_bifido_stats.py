import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, dunnett
from statsmodels.stats.multitest import multipletests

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

def get_urea_color(conc):
    if conc == 0: return 'black'
    elif 0.3 <= conc <= 0.9: return 'magenta'
    elif 1.2 <= conc <= 3.0: return 'silver'
    else: return 'green'

CONC_COLORS = [get_urea_color(c) for c in UREA_CONCS]
REPL_ROWS = ['B', 'C', 'D', 'E', 'F', 'G']
CONC_COLS = list(range(2, 12))
ALL_ROWS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
ALL_COLS = list(range(1, 13))
BLANK_WELLS = [f"{r}{c}" for r in ALL_ROWS for c in ALL_COLS if r in ['A', 'H'] or c in [1, 12]]

def parse_time_to_hours(val):
    if pd.isna(val): return 0.0
    if hasattr(val, 'hour'): return val.hour + (val.minute / 60.0) + (val.second / 3600.0)
    val_str = str(val).strip()
    parts = val_str.split(':')
    if len(parts) == 3:
        try: return float(parts[0]) + (float(parts[1]) / 60.0) + (float(parts[2]) / 3600.0)
        except ValueError: pass
    try: return float(val)
    except ValueError: return 0.0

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
    return blanked_sheets

def p_to_asterisks(p):
    if p < 0.001: return '***'
    elif p < 0.01: return '**'
    elif p < 0.05: return '*'
    return ''

def format_p_value(p):
    if p < 0.001: return "p<0.001"
    return f"p={p:.3f}"

def run_stat_test(reps_matrix, method='ttest_unadjusted'):
    control_samples = reps_matrix[:, 0]
    p_vals = []

    if method == 'dunnett':
        samples = [reps_matrix[:, i] for i in range(1, reps_matrix.shape[1])]
        res = dunnett(*samples, control=control_samples)
        p_vals = res.pvalue
    else:
        for i in range(1, reps_matrix.shape[1]):
            _, p = ttest_ind(control_samples, reps_matrix[:, i], equal_var=False)
            p_vals.append(p)
        
        if method == 'ttest_fdr':
            _, p_vals, _, _ = multipletests(p_vals, method='fdr_bh')

    return p_vals

def generate_bifido_plot(strain_data_dict, method='ttest_unadjusted', use_numeric_p=False, output_filename="", baseline_y=0.0, y_lim=(-0.006, 0.016)):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    titles = {
        'ttest_unadjusted': "Unadjusted Welch's t-test",
        'ttest_fdr': "Welch's t-test + FDR Correction",
        'dunnett': "Dunnett's Test"
    }
    label_type = "Numeric P-Values" if use_numeric_p else "Asterisks"
    title_text = f"Bifidobacterium Growth Response ({titles[method]} - {label_type})"

    for idx, strain_name in enumerate(STRAIN_NAMES):
        ax = axes_flat[idx]
        sheet_key = str(idx + 1)

        if sheet_key in strain_data_dict:
            reps_matrix = strain_data_dict[sheet_key]
            mean_vals = np.mean(reps_matrix, axis=0)

            ax.axhline(baseline_y, color='lightgrey', linestyle=':', linewidth=1.2, zorder=1)

            # Restored original alpha=0.6
            for row_vals in reps_matrix:
                for x_i, val, col in zip(X_INDICES, row_vals, CONC_COLORS):
                    ax.scatter(x_i, val, color=col, alpha=0.6, s=25, zorder=2)

            for x_i, val, col in zip(X_INDICES, mean_vals, CONC_COLORS):
                ax.scatter(x_i, val, color=col, s=70, edgecolor='black', linewidth=0.8, zorder=3)

            p_vals = run_stat_test(reps_matrix, method=method)

            for i, p_val in enumerate(p_vals, start=1):
                if use_numeric_p:
                    text_disp = format_p_value(p_val)
                    text_color = 'red' if p_val < 0.05 else 'black'
                    font_weight = 'bold' if p_val < 0.05 else 'normal'
                    rot = 90
                else:
                    text_disp = p_to_asterisks(p_val)
                    text_color = 'black'
                    font_weight = 'bold'
                    rot = 0

                if text_disp:
                    ax.text(X_INDICES[i], 0.015, text_disp, ha='center', va='center', rotation=rot,
                            fontsize=8, fontweight=font_weight, color=text_color, zorder=4)

            ax.text(0.95, 0.92, strain_name, transform=ax.transAxes,
                    fontsize=9, fontweight='bold', fontstyle='italic',
                    ha='right', va='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

        ax.set_xticks(X_INDICES)
        ax.set_xticklabels(UREA_LABELS)
        ax.set_ylim(y_lim)

    fig.supxlabel("Urea Concentration (mM)", fontsize=12, fontweight='bold')
    fig.supylabel(r"$\Delta$ OD", fontsize=12, fontweight='bold')
    plt.suptitle(title_text, fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300)
    plt.close()

def main():
    blanked_ts = process_and_blank_timeseries("RawData.xlsx")
    plot_data = {}
    for sheet_key, df in blanked_ts.items():
        time_col = [c for c in df.columns if str(c).lower() == 'time'][0]
        df_sorted = df.copy()
        df_sorted['hours'] = [parse_time_to_hours(t) for t in df_sorted[time_col]]
        
        initial_df = df_sorted[df_sorted['hours'] <= (10.0 / 60.0)]
        if len(initial_df) == 0: initial_df = df_sorted.iloc[:1]

        mid_df = df_sorted[(df_sorted['hours'] >= 4.0) & (df_sorted['hours'] <= 6.0)]
        if len(mid_df) == 0: mid_df = df_sorted.iloc[len(df_sorted)//2 : len(df_sorted)//2 + 2]

        reps_data = {r: [] for r in REPL_ROWS}
        for col_num in CONC_COLS:
            for r in REPL_ROWS:
                well_id = f"{r}{col_num}"
                reps_data[r].append(mid_df[well_id].mean() - initial_df[well_id].mean())

        plot_data[sheet_key] = np.array([reps_data[r] for r in REPL_ROWS])

    # Runs all 4 required statistical workflows
    generate_bifido_plot(plot_data, method='ttest_unadjusted', use_numeric_p=False, output_filename="Bifido_1_ttest_unadjusted_asterisks.pdf")
    generate_bifido_plot(plot_data, method='ttest_fdr', use_numeric_p=False, output_filename="Bifido_2_ttest_FDR_asterisks.pdf")
    generate_bifido_plot(plot_data, method='dunnett', use_numeric_p=False, output_filename="Bifido_3_Dunnett_asterisks.pdf")
    generate_bifido_plot(plot_data, method='ttest_unadjusted', use_numeric_p=True, output_filename="Bifido_4_ttest_unadjusted_pvalues.pdf")

if __name__ == "__main__":
    main()