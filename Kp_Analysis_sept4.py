import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Global Typography & Style Configuration
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

def convert_timestamp_to_hours(timestamp):
    """Convert timestamp (d.HH:MM:SS or HH:MM:SS) to float hours."""
    timestamp = str(timestamp).strip()
    if "." in timestamp:
        days = float(timestamp.split(".")[0])
        ts_day = timestamp.split(".")[1]
    else:
        days = 0.0
        ts_day = timestamp

    parts = [float(x) for x in ts_day.split(":")]
    return 24 * days + parts[0] + parts[1] / 60.0 + parts[2] / 3600.0

def get_urea_color(conc):
    if conc == 0:
        return 'black'          # Control: 0 mM urea
    elif 0.1 <= conc <= 1.0:
        return 'magenta'        # Physiological
    elif 1.2 <= conc <= 3.0:
        return 'silver'         # Formula values
    else:
        return 'green'          # Supraphysiological

def main():
    # --- CONFIGURATION ---
    input_file = "All_Data.xlsx"
    target_sheet = "Kp"  # Klebsiella pneumoniae sheet name
    
    # Target time window: 24 h (23 to 25 hours) matching reference script
    start_h, end_h = 23.0, 25.0
    
    # Experimental concentrations (Cols 2-11)
    b_df_concs = [0.0, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]
    c_eg_concs = [1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 5.0, 10.0, 20.0]
    
    # Map well metadata (Replicates and Urea concentrations)
    well_metadata = {}
    for idx, col_num in enumerate(range(2, 12)):
        c_str = str(col_num)
        well_metadata[f'B{c_str}'] = {'rep': 'Rep1', 'urea': b_df_concs[idx]}
        well_metadata[f'C{c_str}'] = {'rep': 'Rep1', 'urea': c_eg_concs[idx]}
        well_metadata[f'D{c_str}'] = {'rep': 'Rep2', 'urea': b_df_concs[idx]}
        well_metadata[f'E{c_str}'] = {'rep': 'Rep2', 'urea': c_eg_concs[idx]}
        well_metadata[f'F{c_str}'] = {'rep': 'Rep3', 'urea': b_df_concs[idx]}
        well_metadata[f'G{c_str}'] = {'rep': 'Rep3', 'urea': c_eg_concs[idx]}

    # Define outer rim blank wells
    blank_wells = [f"A{c}" for c in range(1, 13)] + [f"H{c}" for c in range(1, 13)]
    for r in ["B", "C", "D", "E", "F", "G"]:
        blank_wells.extend([f"{r}1", f"{r}12"])
    blank_wells = list(set(blank_wells))

    # --- DATA PROCESSING & BLANKING ---
    df = pd.read_excel(input_file, sheet_name=target_sheet)
    times_in_hours = np.array([convert_timestamp_to_hours(t) for t in df["Time"]])

    # Subtract average background blank
    existing_blanks = [w for w in blank_wells if w in df.columns]
    avg_blank = df[existing_blanks].mean().mean()
    
    blanked_df = df.copy()
    data_cols = [col for col in df.columns if col != "Time"]
    blanked_df[data_cols] = blanked_df[data_cols] - avg_blank

    # Save Blanked Data to Excel
    with pd.ExcelWriter('Blankeddata_Kp.xlsx') as writer:
        blanked_df.to_excel(writer, sheet_name=target_sheet, index=False)

    # --- 1. MULTI-PANEL GROWTH CURVE PDF ---
    all_concs = sorted(list(set(b_df_concs + c_eg_concs)))
    with PdfPages("Growth_Curves_Kp.pdf") as pdf:
        fig, axes = plt.subplots(4, 5, figsize=(18, 12), sharex=True, sharey=True)
        axes_flat = axes.flatten()

        for idx, conc in enumerate(all_concs):
            if idx >= len(axes_flat):
                break
            ax = axes_flat[idx]
            
            target_wells = [w for w, meta in well_metadata.items() if meta['urea'] == conc]
            
            for w in target_wells:
                if w in blanked_df.columns:
                    ax.plot(times_in_hours, blanked_df[w].values, alpha=0.7, linewidth=1.2)

            ax.set_title(f"{conc} mM Urea", fontsize=10, fontweight='bold')
            # Grid lines removed from individual subplots
            ax.grid(False)

        fig.supxlabel("Time (Hours)", fontsize=12, fontweight='bold')
        fig.supylabel("Blanked OD", fontsize=12, fontweight='bold')
        plt.suptitle("Growth Curves: Klebsiella pneumoniae", fontsize=14, fontweight='bold', fontstyle='italic')
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

    # --- CALCULATE DELTA OD (23-25h Avg minus 0-10m Avg) ---
    init_mask = times_in_hours <= (10.0 / 60.0)
    final_mask = (times_in_hours >= start_h) & (times_in_hours <= end_h)

    records = []
    for well, meta in well_metadata.items():
        if well in blanked_df.columns:
            od_init = np.mean(blanked_df[well].values[init_mask]) if np.any(init_mask) else blanked_df[well].values[0]
            od_final = np.mean(blanked_df[well].values[final_mask]) if np.any(final_mask) else np.mean(blanked_df[well].values[-2:])
            
            delta_od = od_final - od_init
            records.append({
                'Well': well,
                'Replicate': meta['rep'],
                'Urea': meta['urea'],
                'Delta_OD': delta_od
            })

    summary_df = pd.DataFrame(records)

    # Filter to concentrations <= 10.0 mM for the plot
    summary_df = summary_df[summary_df['Urea'] <= 10.0]
    unique_concs = sorted(summary_df['Urea'].unique())
    x_indices = np.arange(len(unique_concs))
    conc_to_x = {c: idx for idx, c in enumerate(unique_concs)}

    # Updated helper function: No grid lines + top-right species label
    def render_summary_plot(y_col, y_label, title_text, output_filename, baseline_y, y_lim):
        plt.figure(figsize=(10, 6))
        ax = plt.gca()
        
        ax.axhline(baseline_y, color='lightgrey', linestyle=':', linewidth=1.2, zorder=1)

        # Scatter plot for individual replicates
        for _, row in summary_df.iterrows():
            x_i = conc_to_x[row['Urea']]
            col = get_urea_color(row['Urea'])
            ax.scatter(x_i, row[y_col], color=col, alpha=0.6, s=30, zorder=2)

        # Scatter plot for means
        mean_df = summary_df.groupby('Urea')[y_col].mean().reset_index()
        for _, row in mean_df.iterrows():
            x_i = conc_to_x[row['Urea']]
            col = get_urea_color(row['Urea'])
            ax.scatter(x_i, row[y_col], color=col, s=80, edgecolor='black', linewidth=0.8, zorder=3)

        ax.set_xticks(x_indices)
        ax.set_xticklabels([str(c) for c in unique_concs], rotation=45, fontsize=9)
        if y_lim:
            ax.set_ylim(y_lim)
        
        # In-plot species box (top-right corner)
        ax.text(0.95, 0.92, "Klebsiella pneumoniae", transform=ax.transAxes,
                fontsize=10, fontweight='bold', fontstyle='italic',
                ha='right', va='top', 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

        plt.xlabel("Urea Concentration (mM)", fontsize=11, fontweight='bold')
        plt.ylabel(y_label, fontsize=11, fontweight='bold')
        plt.title(title_text, fontsize=12, fontweight='bold')
        
        # Grid lines disabled
        ax.grid(False)
        
        plt.tight_layout()
        plt.savefig(output_filename, dpi=300)
        plt.close()

    # --- 2. PLOT 3: DELTA OD PLOT (24h Window) ---
    render_summary_plot(
        y_col='Delta_OD',
        y_label=r"$\Delta$ OD at 600 nm",
        title_text="24h Delta OD Response",
        output_filename="Kp_Plot3_DeltaOD.pdf",
        baseline_y=0.0,
        y_lim=(0.2, 0.45)  # Set to None for auto-scale, or pass your preferred tuple e.g. (-0.1, 1.5)
    )

    # --- 3. PLOT 5: FOLD CHANGE RELATIVE TO 0 mM CONTROL ---
    ctrl_mean = summary_df[summary_df['Urea'] == 0.0]['Delta_OD'].mean()
    if ctrl_mean == 0 or np.isnan(ctrl_mean):
        ctrl_mean = 0.001

    summary_df['Fold_Change'] = summary_df['Delta_OD'] / ctrl_mean

    render_summary_plot(
        y_col='Fold_Change',
        y_label="Fold Change Relative to 0 mM Control",
        title_text="Fold Change Response",
        output_filename="Kp_Plot5_FoldChange.pdf",
        baseline_y=1.0,
        y_lim=(-2, 5)
    )

    print("Kp analysis pipeline completed successfully!")

if __name__ == '__main__':
    main()
    sys.exit(0)