"""Illustrative separate walkthrough folder.

The course's Sheet 3 walkthrough code/data was not present in the uploaded Week 4
screenshots. This small example is provided as a reproducible placeholder, not
as a claim that it exactly reproduces the course walkthrough.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    # Simple illustrative input: study hours and attendance predict pass/fail.
    data = pd.DataFrame({
        "study_hours": [1, 2, 2.5, 3, 4, 4.5, 5, 6, 6.5, 7, 8, 9],
        "attendance":  [40, 45, 50, 55, 60, 65, 70, 72, 80, 85, 90, 95],
        "passed":      [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    })
    X = data[["study_hours", "attendance"]]
    y = data["passed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=9, stratify=y
    )
    model = DecisionTreeClassifier(max_depth=3, random_state=9)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    result = (
        "ILLUSTRATIVE WALKTHROUGH\n"
        f"Rows={len(data)}; features=study_hours, attendance; target=passed.\n"
        f"Test accuracy={accuracy_score(y_test, predictions):.3f}\n"
        "This is not the exact Sheet 3 walkthrough because that material was not supplied."
    )
    print(result)
    (OUT / "walkthrough_report.txt").write_text(result, encoding="utf-8")

if __name__ == "__main__":
    main()
