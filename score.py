"""Score one image-text pair from the command line."""
import argparse
import json

from visexmem import VisExMEM


def main():
    parser = argparse.ArgumentParser(description="Score an image-text pair with VisExMEM.")
    parser.add_argument("--image", required=True, help="path to the image")
    parser.add_argument("--text", required=True, help="caption or prompt")
    parser.add_argument("--model", default="subha-roy/VisExMEM-9B")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    result = VisExMEM(args.model).score(args.image, args.text)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"VisExMEM score: {result['score']:.2f}\n")
    for r in result["claims"]:
        print(f"{r['score']:.2f}  {r['type']:<10} {r['claim']}")


if __name__ == "__main__":
    main()
