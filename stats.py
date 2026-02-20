import os
import json
import statistics
import math

LOG_DIR = "logs-node"          # change this if your json files are elsewhere
OUTPUT_FILE = "node_result_stat.txt"


def ceil_2(x):
    if x != x:  # handle nan
        return x
    return math.ceil(x * 100) / 100


def compute_stats(values):
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    with open(OUTPUT_FILE, "w") as out:
        for filename in sorted(os.listdir(LOG_DIR)):
            if not filename.endswith(".json"):
                continue

            filepath = os.path.join(LOG_DIR, filename)

            with open(filepath, "r") as f:
                data = json.load(f)

            auprc_values = [entry["auprc"] for entry in data if "auprc" in entry]
            auc_values   = [entry["auc"]   for entry in data if "auc" in entry]

            auprc_mean, auprc_std = compute_stats(auprc_values)
            auc_mean, auc_std     = compute_stats(auc_values)

            auprc_mean = ceil_2(auprc_mean)
            auprc_std  = ceil_2(auprc_std)
            auc_mean   = ceil_2(auc_mean)
            auc_std    = ceil_2(auc_std)

            out.write(f"{filename}\n")
            out.write(f"  AUPRC: {auprc_mean:.2f} ± {auprc_std:.2f}\n")
            out.write(f"  AUC:   {auc_mean:.2f} ± {auc_std:.2f}\n")
            out.write("\n")

    print(f"Statistics written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()