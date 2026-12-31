# Nova Bank Credit Risk Dataset

File: `credit_risk_dataset.csv`

- **Raw records:** 32,581
- **Cleaned records used in training and dashboard:** 32,411 (after removing 165 exact duplicate rows and 5 rows with `person_age > 100`)
- **Outliers handled during training:** 2 rows with `person_emp_length > 60` are set to missing and median-imputed inside the model pipeline
- **Target column:** `loan_status` (`0` = repaid / non-default, `1` = default; cleaned default rate: `21.87%`)

## Columns

| Column | Description |
| --- | --- |
| `person_age` | Borrower age in years |
| `person_income` | Annual income in USD |
| `person_home_ownership` | Home ownership status (`MORTGAGE`, `OTHER`, `OWN`, `RENT`) |
| `person_emp_length` | Employment length in years (contains missing values) |
| `loan_intent` | Loan purpose (`DEBTCONSOLIDATION`, `EDUCATION`, `HOMEIMPROVEMENT`, `MEDICAL`, `PERSONAL`, `VENTURE`) |
| `loan_grade` | Lender-assigned loan grade (`A` lowest risk to `G` highest risk) |
| `loan_amnt` | Requested loan principal in USD |
| `loan_int_rate` | Lender-assigned interest rate % (contains missing values) |
| `loan_status` | Loan outcome (`0` = repaid, `1` = default) |
| `loan_percent_income` | Loan principal divided by annual income |
| `cb_person_default_on_file` | Historical default flag (`Y` / `N`) |
| `cb_person_cred_hist_length` | Length of credit history in years |

> **Note:** Missing values in `person_emp_length` (887 after cleaning) and `loan_int_rate` (3,094 after cleaning) are imputed with the training-set median inside the scikit-learn preprocessing pipeline.
