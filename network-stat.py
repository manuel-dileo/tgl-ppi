import argparse
from dataset import load_ppi

def main():
    parser = argparse.ArgumentParser(description="Load and inspect a temporal PPI graph")
    parser.add_argument(
        "--ppi",
        type=str,
        required=True,
        help="Name of the PPI (e.g. YW, IC, etc.)"
    )
    args = parser.parse_args()

    result = load_ppi(args.ppi)
    temporal_graph = result["graphs"]

    print(f"Loaded PPI: {args.ppi}")
    print(f"Number of temporal snapshots: {len(temporal_graph)}\n")

    print(temporal_graph)

if __name__ == "__main__":
    main()
