import argparse
import pandas as pd
from extractor import EntityExtractor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--narration", type=str)
    parser.add_argument("--input",     type=str)
    parser.add_argument("--output",    type=str, default="output.csv")
    args = parser.parse_args()

    extractor = EntityExtractor()

    if args.narration:
        print(f"\ninput  : {args.narration}")
        print(f"entity : {extractor.extract(args.narration)}\n")

    elif args.input:
        df = pd.read_csv(args.input)
        if "Description" not in df.columns:
            raise ValueError("input csv must have a 'Description' column")
        df["predicted_entity"] = extractor.extract_batch(df["Description"])
        df.to_csv(args.output, index=False)
        print(f"done — saved to {args.output}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
