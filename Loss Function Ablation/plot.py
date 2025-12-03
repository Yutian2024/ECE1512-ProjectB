import json
import matplotlib.pyplot as plt
import pandas as pd
import os

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
# List the filenames of the logs_loss you want to process
LOG_FILES = [
    './logs_loss/camelyon16_abmil_ce_gamma2.0.json',
    './logs_loss/camelyon16_abmil_focal_gamma1.0.json',
    './logs_loss/camelyon16_abmil_focal_gamma2.0.json',
    './logs_loss/camelyon17_ce_gamma2.0.json',
    './logs_loss/camelyon17_focal_gamma1.0.json',
    './logs_loss/camelyon17_focal_gamma2.0.json',
    "./logs_loss/bracs_abmil_ce_gamma2.0.json",
    "./logs_loss/bracs_abmil_focal_gamma1.0.json",
    "./logs_loss/bracs_abmil_focal_gamma2.0.json",
    "./logs_loss/bracs_entmax_focal_gamma1.0.json",
    "./logs_loss/bracs_entmax_focal_gamma2.0.json",
    "./logs_loss/bracs_multihead_focal_gamma1.0.json",
    "./logs_loss/bracs_multihead_focal_gamma2.0.json"
]

# Output directory for images (creates it if it doesn't exist)
OUTPUT_DIR = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------
# PROCESSING SCRIPT
# ---------------------------------------------------------
def process_logs(file_list):
    summary_data = []

    for filename in file_list:
        if not os.path.exists(filename):
            print(f"Warning: File {filename} not found. Skipping.")
            continue

        print(f"Processing {filename}...")
        with open(filename, 'r') as f:
            data = json.load(f)

        # Create a dataframe for easier handling
        df = pd.DataFrame(data)

        # Base name for plots (removes .json extension)
        base_name = os.path.splitext(os.path.basename(filename))[0]

        # Define the metrics to plot
        metrics = [
            ('acc', 'Accuracy', 'lower right'),
            ('loss', 'Loss', 'upper right'),
            ('auc', 'AUROC', 'lower right'),
            ('f1', 'F1 Score', 'lower right')
        ]

        # Generate and save plots
        for metric_key, metric_name, legend_loc in metrics:
            plt.figure(figsize=(10, 6))

            # Plot Validation and Test curves
            plt.plot(df['epoch'], df[f'val_{metric_key}'],
                     label=f'Validation {metric_name}', color='blue', linestyle='-', marker='o', markersize=4)
            plt.plot(df['epoch'], df[f'test_{metric_key}'],
                     label=f'Test {metric_name}', color='red', linestyle='--', marker='x', markersize=4)

            # Styling
            plt.title(f'{metric_name}: Validation vs Test\n({base_name})', fontsize=14)
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel(metric_name, fontsize=12)
            plt.legend(loc=legend_loc)
            plt.grid(True, linestyle='--', alpha=0.7)

            # Save the plot
            plot_filename = os.path.join(OUTPUT_DIR, f"{base_name}_{metric_key}.png")
            plt.savefig(plot_filename, dpi=300)
            plt.close()

        # Find the "Best" epoch (User logic: max(Val F1 + Val AUC))
        # This is often used in MIL to balance precision/recall and ranking capability
        df['score'] = df['val_f1'] + df['val_auc']
        best_idx = df['score'].idxmax()
        best_epoch_row = df.loc[best_idx]

        summary_data.append({
            'Model': base_name,
            'Best Epoch': int(best_epoch_row['epoch']),
            'Val Acc': f"{best_epoch_row['val_acc']:.2f}",
            'Val AUC': f"{best_epoch_row['val_auc']:.3f}",
            'Val F1': f"{best_epoch_row['val_f1']:.3f}",
            'Test Acc': f"{best_epoch_row['test_acc']:.2f}",
            'Test AUC': f"{best_epoch_row['test_auc']:.3f}",
            'Test F1': f"{best_epoch_row['test_f1']:.3f}"
        })

    return pd.DataFrame(summary_data)


if __name__ == "__main__":
    # Run the processing
    df_summary = process_logs(LOG_FILES)

    # Print the summary table
    print("\n" + "=" * 80)
    print("PERFORMANCE SUMMARY (Selected by Max Val F1 + AUC)")
    print("=" * 80)
    print(df_summary.to_string(index=False))

    # Optionally save table to CSV
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "summary_metrics.csv"), index=False)
    print(f"\nPlots and summary saved to '{OUTPUT_DIR}/'")