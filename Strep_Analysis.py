import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set global typography to Arial
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# ==========================================
# CONFIGURATION & METADATA
# ==========================================
STRAINS = {
    'SA': 'Streptococcus australis',
    'SC': 'Streptococcus cristatus',
    'SG': 'Streptococcus gordonii',
    'Kp': 'Klebsiella pneumoniae',
    'SP': 'Streptococcus parasanguinis',
    'SS': 'Streptococcus sanguinis',
    'SsB': 'Streptococcus sobrinus'
}

# Grid mapping (2 rows x 4 cols)
# Top Row: SA, SC, SG, Kp
# Bottom Row: SP, SS, SsB, [Legend]
PANEL_ORDER = ['SA', 'SC', 'SG', 'Kp', 'SP', 'SS', 'SsB']

UREA_CONCS = [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 3.0, 5.0, 10.0]
UREA_LABELS = [str(x) for x in UREA_CONCS]
X_INDICES = np.arange(len(UREA_CONCS))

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

PH_STANDARDS = [6.51, 6.8, 7.0, 7.09, 7.18, 7.4, 7.6, 7.9, 8.1, 8.3]
REPLICATE_ROWS = {'Rep 1': 'B', 'Rep 2': 'C', 'Rep 3': 'D', 'Rep 4': 'E'}

GRID_ROWS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
GRID_COLS = list(range(1, 13))
EXPECTED_WELLS = [f"{r}{c}" for r in GRID_ROWS for c in GRID_COLS]

# ==========================================
# EXCEL PARSING FUNCTION
# ==========================================
def extract_8x12_matrix(excel_filename):
    df = pd.read_excel(excel_filename, header=None)
    
    well_ids = df.iloc[17, 2:98].values
    vals_430 = pd.to_numeric(df.iloc[18, 2:98].values, errors='coerce')
    vals_560 = pd.to_numeric(df.iloc[20, 2:98].values, errors='coerce')

    grid_430 = pd.DataFrame(index=GRID_ROWS, columns=GRID_COLS, dtype=float)
    grid_560 = pd.DataFrame(index=GRID_ROWS, columns=GRID_COLS, dtype=float)

    for i, (well, val430, val560) in enumerate(zip(well_ids, vals_430, vals_560)):
        well_str = str(well).strip()
        r_label, c_label = None, None
        if len(well_str) >= 2 and well_str[0].upper() in GRID_ROWS and well_str[1:].isdigit():
            r_label = well_str[0].upper()
            c_label = int(well_str[1:])
        else:
            if i < len(EXPECTED_WELLS):
                fallback_well = EXPECTED_WELLS[i]
                r_label = fallback_well[0]
                c_label = int(fallback_well[1:])

        if r_label in GRID_ROWS and c_label in GRID_COLS:
            grid_430.loc[r_label, c_label] = val430
            grid_560.loc[r_label, c_label] = val560

    return grid_430, grid_560

def calculate_blank_subtracted_ratios(df_430, df_560):
    blank_430 = df_430.loc['A'].mean()
    blank_560 = df_560.loc['A'].mean()
    
    adj_430 = (df_430 - blank_430).clip(lower=0.001)
    adj_560 = (df_560 - blank_560).clip(lower=0.001)
    
    return adj_560 / adj_430, adj_430, adj_560

# ==========================================
# PLOTTING HELPERS
# ==========================================
def render_subplot_data(ax, data_matrix, strain_name):
    """Renders scatters, baseline, and top-right internal strain label."""
    ax.axhline(0.0, color='lightgrey', linestyle=':', linewidth=1.2, zorder=1)
    
    mean_vals = np.mean(data_matrix, axis=0)

    # Individual replicate points
    for values in data_matrix:
        for x_i, val, col in zip(X_INDICES, values, CONC_COLORS):
            ax.scatter(x_i, val, color=col, alpha=0.5, s=25, zorder=2)

    # Mean points
    for x_i, val, col in zip(X_INDICES, mean_vals, CONC_COLORS):
        ax.scatter(x_i, val, color=col, s=70, edgecolor='black', linewidth=0.6, zorder=3)

    # Place Strain Name in top-right corner inside the plot with explicit space
    ax.text(0.95, 0.92, f"{strain_name}", transform=ax.transAxes,
            fontsize=10, fontweight='bold', fontstyle='italic',
            ha='right', va='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))
    
    ax.grid(False)

def build_7panel_pdf(data_dict, y_label, title_text, output_filename, ylim=None):
    """Generates a 2x4 grid PDF with Kp 4th in top row and Legend below Kp in 8th panel."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for idx, code in enumerate(PANEL_ORDER):
        ax = axes_flat[idx]
        if code in data_dict:
            reps_matrix = np.array(list(data_dict[code].values()))
            render_subplot_data(ax, reps_matrix, STRAINS[code])
            
            # Apply y-axis limits if provided
            if ylim is not None:
                ax.set_ylim(ylim)
        else:
            ax.axis('off')

    fig.supxlabel("Urea Concentration (mM)", fontsize=12, fontweight='bold')
    fig.supylabel(y_label, fontsize=12, fontweight='bold')

    for ax in axes_flat[:7]:
        ax.set_xticks(X_INDICES)
        ax.set_xticklabels(UREA_LABELS)

    # 8th Panel (Bottom-Right, directly below Kp): Legend
    legend_ax = axes_flat[7]
    legend_ax.axis('off')

    legend_ax.scatter([], [], color='#666666', alpha=0.5, s=30, label='Replicates')
    legend_ax.scatter([], [], color='#333333', s=80, edgecolor='black', linewidth=0.8, label='Mean (N=4 for Panel A and N=6 for Panel B)')
    legend_ax.scatter([], [], color='black', s=50, label='Control (0 mM)')
    legend_ax.scatter([], [], color='magenta', s=50, label='Physiological (0-1 mM)')
    legend_ax.scatter([], [], color='silver', s=50, label='Formula (1–3 mM)')
    legend_ax.scatter([], [], color='green', s=50, label='Supraphysiological (>3 mM)')

    legend_ax.legend(loc='center', frameon=False, fontsize=10, title="Legend", title_fontsize=11)

    plt.suptitle(title_text, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_filename)
    plt.close()

# ==========================================
# MAIN PIPELINE
# ==========================================
def run_pipeline():
    strain_16h_sub_ratios = {}
    strain_delta_sub_ratios = {}
    
    strain_delta_a430 = {}
    strain_delta_a560 = {}

    std_a430_strep = []
    std_a560_strep = []
    
    std_a430_kp = None
    std_a560_kp = None

    # --------------------------------------
    # 1. PROCESS ALL EXCEL FILES
    # --------------------------------------
    for code, full_name in STRAINS.items():
        xlsx_t0 = f"Time0_{code}.xlsx"
        xlsx_t16 = f"Time16h_{code}.xlsx"

        if not os.path.exists(xlsx_t0) or not os.path.exists(xlsx_t16):
            print(f"Skipping {full_name}: Missing {xlsx_t0} or {xlsx_t16}")
            continue

        print(f"Processing {full_name}...")
        grid430_t0, grid560_t0 = extract_8x12_matrix(xlsx_t0)
        grid430_t16, grid560_t16 = extract_8x12_matrix(xlsx_t16)

        ratio_t0, adj430_t0, adj560_t0 = calculate_blank_subtracted_ratios(grid430_t0, grid560_t0)
        ratio_t16, adj430_t16, adj560_t16 = calculate_blank_subtracted_ratios(grid430_t16, grid560_t16)

        delta_ratio = ratio_t16 - ratio_t0
        delta_430 = adj430_t16 - adj430_t0
        delta_560 = adj560_t16 - adj560_t0

        # Matrix extractions
        rep_16h_matrix = np.array([ratio_t16.loc[row, range(2, 12)].values for row in REPLICATE_ROWS.values()])
        rep_delta_matrix = np.array([delta_ratio.loc[row, range(2, 12)].values for row in REPLICATE_ROWS.values()])
        rep_430_matrix = np.array([delta_430.loc[row, range(2, 12)].values for row in REPLICATE_ROWS.values()])
        rep_560_matrix = np.array([delta_560.loc[row, range(2, 12)].values for row in REPLICATE_ROWS.values()])

        # Control Means (0 mM)
        mean_ctrl_16h = np.mean(rep_16h_matrix[:, 0])
        mean_ctrl_delta = np.mean(rep_delta_matrix[:, 0])
        mean_ctrl_430 = np.mean(rep_430_matrix[:, 0])
        mean_ctrl_560 = np.mean(rep_560_matrix[:, 0])

        strain_16h_sub_ratios[code] = {}
        strain_delta_sub_ratios[code] = {}
        strain_delta_a430[code] = {}
        strain_delta_a560[code] = {}

        for rep_name, row_letter in REPLICATE_ROWS.items():
            rep_16h = ratio_t16.loc[row_letter, range(2, 12)].values
            rep_delta = delta_ratio.loc[row_letter, range(2, 12)].values
            rep_d430 = delta_430.loc[row_letter, range(2, 12)].values
            rep_d560 = delta_560.loc[row_letter, range(2, 12)].values

            strain_16h_sub_ratios[code][rep_name] = rep_16h - mean_ctrl_16h
            strain_delta_sub_ratios[code][rep_name] = rep_delta - mean_ctrl_delta
            
            strain_delta_a430[code][rep_name] = rep_d430 - mean_ctrl_430
            strain_delta_a560[code][rep_name] = rep_d560 - mean_ctrl_560

        # Extract Standard Curve Row F
        if code == 'Kp':
            std_a430_kp = adj430_t16.loc['F', range(2, 12)].values
            std_a560_kp = adj560_t16.loc['F', range(2, 12)].values
        else:
            std_a430_strep.append(adj430_t16.loc['F', range(2, 12)].values)
            std_a560_strep.append(adj560_t16.loc['F', range(2, 12)].values)

    # --------------------------------------
    # 2. GENERATE RATIO PDFS
    # --------------------------------------
    # 16h Endpoint Ratios (Y-limits set to -0.3 to 0.6)
    build_7panel_pdf(
        data_dict=strain_16h_sub_ratios,
        y_label="A560/430",
        title_text="Control-Subtracted Endpoint Ratio at 16h Across Strains",
        output_filename="All_Strains_16h_Ratio_7Panels.pdf",
        ylim=(-0.3, 0.6)
    )

    # Net 16h - 0h Delta Ratios
    build_7panel_pdf(
        data_dict=strain_delta_sub_ratios,
        y_label="$\Delta$A560/430",
        title_text="Kinetic Ratio Shift (16h - 0h)",
        output_filename="All_Strains_Delta_16h_0h_Ratio_7Panels.pdf"
    )

    # --------------------------------------
    # 3. DUAL WAVELENGTH STANDARD CURVES & EXTRAPOLATION
    # --------------------------------------
    if std_a430_strep and std_a560_strep:
        # Strep Standard Curve
        mean_std_430_strep = np.mean(std_a430_strep, axis=0)
        mean_std_560_strep = np.mean(std_a560_strep, axis=0)
        slope_430_strep, _ = np.polyfit(PH_STANDARDS, mean_std_430_strep, 1)
        slope_560_strep, _ = np.polyfit(PH_STANDARDS, mean_std_560_strep, 1)

        # Kp Standard Curve (using its own plate)
        if std_a430_kp is not None and std_a560_kp is not None:
            slope_430_kp, _ = np.polyfit(PH_STANDARDS, std_a430_kp, 1)
            slope_560_kp, _ = np.polyfit(PH_STANDARDS, std_a560_kp, 1)
        else:
            slope_430_kp, slope_560_kp = slope_430_strep, slope_560_strep

        # Calculate ΔpH using matching strain slopes
        strain_delta_ph = {}
        for code in STRAINS.keys():
            if code not in strain_delta_a430:
                continue

            mat_430 = np.array(list(strain_delta_a430[code].values()))
            mat_560 = np.array(list(strain_delta_a560[code].values()))

            s430 = slope_430_kp if code == 'Kp' else slope_430_strep
            s560 = slope_560_kp if code == 'Kp' else slope_560_strep

            delta_ph_from_430 = mat_430 / s430
            delta_ph_from_560 = mat_560 / s560

            combined_delta_ph = (delta_ph_from_430 + delta_ph_from_560) / 2.0
            
            strain_delta_ph[code] = {
                f"Rep {i+1}": combined_delta_ph[i] for i in range(len(combined_delta_ph))
            }

        # Generate ΔpH PDF
        build_7panel_pdf(
            data_dict=strain_delta_ph,
            y_label="Averaged Relative pH Shift ($\Delta$pH)",
            title_text="Extrapolated $\Delta$pH Shift Across Strains (Dual-Wavelength Calibration)",
            output_filename="All_Strains_Extrapolated_Delta_pH_7Panels.pdf"
        )

    print("\nExecution complete! PDF outputs generated in 2x4 7-panel grid layout:")
    print(" - All_Strains_16h_Ratio_7Panels.pdf")
    print(" - All_Strains_Delta_16h_0h_Ratio_7Panels.pdf")
    print(" - All_Strains_Extrapolated_Delta_pH_7Panels.pdf")

if __name__ == "__main__":
    run_pipeline()