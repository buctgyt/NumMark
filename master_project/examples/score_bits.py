"""Score a caller-provided extracted bit string. '?' denotes an erasure."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rp1"))
from benchmark_contract_v1 import score_information_bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message_hex", help="original message as hexadecimal bytes")
    parser.add_argument("extracted", help="one 0, 1 or ? per original bit, MSB first")
    args = parser.parse_args()
    try:
        message = bytes.fromhex(args.message_hex)
        bits = [{"0": 0, "1": 1, "?": -1}[c] for c in args.extracted]
        print(json.dumps(score_information_bits(bits, message), indent=2))
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
