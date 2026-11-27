import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, dunnett
from statsmodels.stats.multitest import multipletests

plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

STRAINS = {
    'SA': 'Streptococcus australis',
    'SC': 'Streptococcus cristatus',
    'SG': 'Streptococcus gordonii',
    'Kp': 'Klebsiella pneumoniae',
    'SP': 'Streptococcus parasanguinis',
    'SS': 'Streptococcus sanguinis',
    'SsB': 'Streptococcus sobrinus'
}

PANEL_ORDER = ['SA', 'SC', 'SG', 'Kp', 'SP', 'SS', 'SsB']
UREA_CONCS = [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 3.0, 5.0, 10.0]
UREA_LABELS = [str(x) for x in UREA_CONCS]
X_INDICES = np.arange(len(UREA_CONCS))

def get_urea_color(conc):
    if conc == 0: return 'black'
    elif 0.3 <= conc <= 0.9: return 'magenta'
    elif 1.2 <= conc <= 3.0: return 'silver'
    else: return 'green'

CONC_COLORS = [get_urea_color(c) for c in UREA_CONCS]
REPLICATE_ROWS = {'Rep 1': 'B', 'Rep 2': 'C', 'Rep 3': 'D', 'Rep 4': 'E'}
GRID_ROWS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
GRID_COLS = list(range(1, 13))

def extract_8x12_matrix(excel_filename):
    df = pd.read_excel(excel_filename, header=None)
    well_ids = df.iloc[17, 2:98].values
    vals_430 = pd.to_numeric(df.iloc[18, 2:98].values, errors='coerce')
    vals_560 = pd.to_numeric(df.iloc[20, 2:98].values, errors='coerce')

    grid_430 = pd.DataFrame(index=GRID_ROWS, columns=GRID_COLS, dtype=float)
    grid_560 = pd.DataFrame(index=GRID_ROWS, columns=GRID_COLS, dtype=float)

    for well, val430, val560 in zip(well_ids, vals_430, vals_560):
        well_str = str(well).strip()
        if len(well_str) >= 2 and well_str[0].upper() in GRID_ROWS and well_str[1:].isdigit():
            r_label, c_label = well_str[0].upper(), int(well_str[1:])
            grid_430.loc[r_label, c_label] = val430
            grid_560.loc[r_label, c_label] = val560

    return grid_430, grid_560

def calculate_blank_subtracted_ratios(df_430, df_560):
    blank_430 = df_430.loc['A'].mean()
    blank_560 = df_560.loc['A'].mean()
    adj_430 = (df_430 - blank_430).clip(lower=0.001)
    adj_560 = (df_560 - blank_560).clip(lower=0.001)
    return adj_560 / adj_430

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

def generate_strep_plot(data_dict, method='ttest_unadjusted', use_numeric_p=False, output_filename=""):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    titles = {
        'ttest_unadjusted': "Unadjusted Welch's t-test",
        'ttest_fdr': "Welch's t-test + FDR Correction",
        'dunnett': "Dunnett's Test"
    }
    label_type = "Numeric P-Values" if use_numeric_p else "Asterisks"
    title_text = f"Streptococcus Endpoint Ratios ({titles[method]} - {label_type})"

    for idx, code in enumerate(PANEL_ORDER):
        ax = axes_flat[idx]
        if code in data_dict:
            reps_matrix = np.array(list(data_dict[code].values()))
            mean_vals = np.mean(reps_matrix, axis=0)

            ax.axhline(0.0, color='lightgrey', linestyle=':', linewidth=1.2, zorder=1)

            for values in reps_matrix:
                for x_i, val, col in zip(X_INDICES, values, CONC_COLORS):
                    ax.scatter(x_i, val, color=col, alpha=0.5, s=25, zorder=2)

            for x_i, val, col in zip(X_INDICES, mean_vals, CONC_COLORS):
                ax.scatter(x_i, val, color=col, s=70, edgecolor='black', linewidth=0.6, zorder=3)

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
                    ax.text(X_INDICES[i], 0.5, text_disp, ha='center', va='center', rotation=rot,
                            fontsize=8, fontweight=font_weight, color=text_color, zorder=4)

            ax.text(0.95, 0.92, STRAINS[code], transform=ax.transAxes,
                    fontsize=10, fontweight='bold', fontstyle='italic',
                    ha='right', va='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

        ax.set_ylim((-0.3, 0.7))

    fig.supxlabel("Urea Concentration (mM)", fontsize=12, fontweight='bold')
    fig.supylabel("A560/430", fontsize=12, fontweight='bold')

    for ax in axes_flat[:7]:
        ax.set_xticks(X_INDICES)
        ax.set_xticklabels(UREA_LABELS)

    legend_ax = axes_flat[7]
    legend_ax.axis('off')
    legend_ax.scatter([], [], color='#666666', alpha=0.5, s=30, label='Replicates')
    legend_ax.scatter([], [], color='#333333', s=80, edgecolor='black', linewidth=0.8, label='Mean')
    legend_ax.legend(loc='center', frameon=False, fontsize=10, title="Legend", title_fontsize=11)

    plt.suptitle(title_text, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_filename)
    plt.close()

def main():
    strain_16h_sub_ratios = {}
    for code in STRAINS.keys():
        xlsx_t16 = f"Time16h_{code}.xlsx"
        if not os.path.exists(xlsx_t16): continue

        grid430_t16, grid560_t16 = extract_8x12_matrix(xlsx_t16)
        ratio_t16 = calculate_blank_subtracted_ratios(grid430_t16, grid560_t16)

        rep_16h_matrix = np.array([ratio_t16.loc[row, range(2, 12)].values for row in REPLICATE_ROWS.values()])
        mean_ctrl_16h = np.mean(rep_16h_matrix[:, 0])

        strain_16h_sub_ratios[code] = {}
        for rep_name, row_letter in REPLICATE_ROWS.items():
            strain_16h_sub_ratios[code][rep_name] = ratio_t16.loc[row_letter, range(2, 12)].values - mean_ctrl_16h

    # 1. Unadjusted t-test (Asterisks)
    generate_strep_plot(strain_16h_sub_ratios, method='ttest_unadjusted', use_numeric_p=False, output_filename="Strep_1_ttest_unadjusted_asterisks.pdf")
    # 2. FDR-adjusted t-test (Asterisks)
    generate_strep_plot(strain_16h_sub_ratios, method='ttest_fdr', use_numeric_p=False, output_filename="Strep_2_ttest_FDR_asterisks.pdf")
    # 3. Dunnett test (Asterisks)
    generate_strep_plot(strain_16h_sub_ratios, method='dunnett', use_numeric_p=False, output_filename="Strep_3_Dunnett_asterisks.pdf")
    # 4. Unadjusted t-test (Numeric P-Values)
    generate_strep_plot(strain_16h_sub_ratios, method='ttest_unadjusted', use_numeric_p=True, output_filename="Strep_4_ttest_unadjusted_pvalues.pdf")

if __name__ == "__main__":
    main()