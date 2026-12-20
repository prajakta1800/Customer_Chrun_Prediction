from pathlib import Path
import numpy as np
import pandas as pd

def generate_dataset(output_path, rows=1200, random_state=42):
    rng = np.random.default_rng(random_state)

    tenure = rng.integers(1, 73, rows)
    charges = rng.normal(72, 22, rows).clip(18, 130).round(2)
    calls = rng.poisson(1.4, rows).clip(0, 8)
    contract = rng.choice(["Month-to-month", "One year", "Two year"],
                          rows, p=[0.55, 0.27, 0.18])

    risk = np.select(
        [contract == "Month-to-month", contract == "One year"],
        [1.0, -0.5], default=-1.0
    )
    score = -1 - 0.035 * tenure + 0.025 * (charges - 70) + 0.48 * calls + risk
    churn = rng.binomial(1, 1 / (1 + np.exp(-score)))

    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, rows + 1)],
        "tenure_months": tenure,
        "monthly_charges": charges,
        "support_calls": calls,
        "contract_type": contract,
        "internet_service": rng.choice(
            ["Fiber", "DSL", "No internet"], rows, p=[0.5, 0.35, 0.15]
        ),
        "payment_method": rng.choice(
            ["Electronic check", "Bank transfer", "Credit card"], rows
        ),
        "churn": churn
    })

    df.loc[rng.choice(rows, max(1, rows // 100), replace=False),
           "monthly_charges"] = np.nan

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Generated {len(df)} customers: {output_path}")
    return df

if __name__ == "__main__":
    generate_dataset(Path(__file__).resolve().parents[1] / "data" / "customer_churn.csv")
