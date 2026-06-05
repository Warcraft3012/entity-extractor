import argparse
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from extractor import EntityExtractor, _rule_extract


def evaluate(df: pd.DataFrame, extractor: EntityExtractor):
    labeled = df[df["Entity"] != "unknown"].copy()
    labeled["predicted"] = extractor.extract_batch(labeled["Description"])
    labeled["rule_only"] = labeled["Description"].apply(lambda x: _rule_extract(x) or "unknown")

    y_true = labeled["Entity"].tolist()
    y_pred = labeled["predicted"].tolist()

    results = {
        "total_labeled":   len(labeled),
        "unique_entities": labeled["Entity"].nunique(),
        "rule_accuracy":   round(accuracy_score(y_true, labeled["rule_only"].tolist()) * 100, 2),
        "hybrid_accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "weighted_f1":     round(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2),
    }
    return results, labeled


def _failure_reason(expected, predicted):
    if predicted == "unknown":
        return "truncated narration"
    if expected in predicted or predicted in expected:
        return "trailing digit ambiguity"
    if expected.upper() in ("UPI-DR", "UPI-CR", "NEFT-DR", "NEFT-CR"):
        return "label noise"
    return "pattern mismatch"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/Narpat_Transactions.xlsx")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    df = pd.read_excel(args.data)
    print(f"\nloaded {len(df)} transactions from {args.data}")

    extractor = EntityExtractor(use_ml_fallback=True)

    if not args.skip_train:
        extractor.train(df)

    results, labeled_df = evaluate(df, extractor)

    print("\n" + "=" * 48)
    print("  results")
    print("=" * 48)
    print(f"  labeled samples    : {results['total_labeled']}")
    print(f"  unique entities    : {results['unique_entities']}")
    print(f"  rule accuracy      : {results['rule_accuracy']}%")
    print(f"  hybrid accuracy    : {results['hybrid_accuracy']}%")
    print(f"  weighted f1        : {results['weighted_f1']}%")
    print("=" * 48)

    failures = labeled_df[labeled_df["predicted"] != labeled_df["Entity"]]
    if not failures.empty:
        print(f"\n{len(failures)} misclassified (showing up to 10)\n")
        for _, row in failures.head(10).iterrows():
            expected  = str(row["Entity"])[:35]
            predicted = str(row["predicted"])[:35]
            print(f"  narration : {str(row['Description'])[:65]}")
            print(f"  expected  : {expected}")
            print(f"  predicted : {predicted}")
            print(f"  reason    : {_failure_reason(expected, predicted)}")
            print()

    out = "data/predictions.csv"
    df["predicted_entity"] = extractor.extract_batch(df["Description"])
    df[["Description", "Entity", "predicted_entity"]].to_csv(out, index=False)
    print(f"predictions saved to {out}\n")


if __name__ == "__main__":
    main()
