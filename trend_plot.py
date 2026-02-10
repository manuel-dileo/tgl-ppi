import os
import json
import matplotlib.pyplot as plt

LOG_DIR = "logs"
RESULTS_DIR = "results"
DATASET = "Ito"   # Gavin, Ho, Uetz, ...

MODELS = ["edgebank","roland",'rolandmem']


def load_auprc(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)
    return [entry["auprc"] for entry in data if "auprc" in entry]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    plt.figure(figsize=(8, 5))

    for model in MODELS:
        matches = [
            fname for fname in os.listdir(LOG_DIR)
            if fname.endswith(".json")
            and "_active_" in fname
            and f"_{model}_" in fname
            and fname.endswith(f"_{DATASET}.json")
        ]

        if len(matches) == 0:
            print(f"No ACTIVE file found for model={model}, dataset={DATASET}")
            continue

        if len(matches) > 1:
            print(f"Multiple ACTIVE files found for model={model}, using {matches[0]}")

        filepath = os.path.join(LOG_DIR, matches[0])
        auprc_values = load_auprc(filepath)

        plt.plot(
            range(len(auprc_values)),
            auprc_values,
            label=model
        )

    plt.xlabel("Snapshot")
    plt.ylabel("AUPRC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = os.path.join(
        RESULTS_DIR,
        f"auprc_trend_active_{DATASET}.pdf"
    )
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
