# Expense Data Cleaning & Exploratory Analysis

**Week 1 · Task 01 · Data Preprocessing.** Built with Python, NumPy, Pandas and Matplotlib.

The project takes a small made-up expense dataset that contains common data problems
(missing values, duplicates, inconsistent text, invalid amounts). It cleans the data,
works out category-wise totals and draws a labelled bar chart.

## Project structure

```
.
├── data/
│   └── expenses.csv            # original raw dataset (20 records, made up)
├── output/
│   ├── clean.csv               # cleaned dataset
│   ├── category_totals.csv     # category-wise totals, count and mean
│   ├── category_totals.png     # labelled bar chart
│   ├── run_output.txt          # console output of the pipeline
│   └── test_results.txt        # testing evidence (unittest run)
├── tests/
│   └── test_expense_analysis.py
├── expense_analysis.py         # cleaning + analysis source code
├── requirements.txt
└── README.md
```

## How to run

You need Python 3.9 or later.

```bash
# 1. install the dependencies
pip install -r requirements.txt

# 2. run the pipeline (reads data/expenses.csv, writes output/)
python expense_analysis.py

#    or with custom paths
python expense_analysis.py --input data/expenses.csv --output output

# 3. run the tests
python -m unittest discover -s tests -v
```

> On Windows, if the ₹ symbol causes a console encoding error, run
> `set PYTHONIOENCODING=utf-8` first (PowerShell: `$env:PYTHONIOENCODING="utf-8"`).

## The dataset

`data/expenses.csv` has the columns `date, category, description, amount, payment_method`
and **20 records**, all made up. These data problems were added on purpose:

| Problem | Example row |
|---|---|
| Exact duplicate rows (2) | `Electricity bill` and `Cab to airport` each appear twice |
| Duplicate hidden by case | `Food, Weekly groceries` and `food, Weekly groceries` |
| Messy category text | `" food "`, `TRANSPORT` |
| Missing amount | `Movie tickets` |
| Non-numeric amount | `Doctor consultation` → `abc` |
| Negative amount | `T-shirt` → `-350` |
| Missing category | `Stationery items` |
| Missing payment method | `Pharmacy medicines` |
| Missing date | `Coffee with friends` |

## Cleaning steps

The steps run in the order below. The order matters.

1. **Trim whitespace** in every text column. Empty or whitespace-only values become missing.
2. **Standardise category case** with title case, so `food`, ` food ` and `FOOD` all become `Food`.
3. **Parse dates** as `YYYY-MM-DD`. A row whose date is missing or invalid is **dropped**,
   because an expense with no date can't be checked or placed in a month.
4. **Convert amounts to numbers.** Non-numeric text and negative values are marked invalid (NaN).
5. **Remove duplicates.** This runs *after* standardising, so case and whitespace variants of
   the same entry are caught too.
6. **Fill categorical gaps.** A missing category becomes `Uncategorized` and a missing payment
   method becomes `Unknown`.
7. **Impute missing or invalid amounts** with the median of the same category (NumPy `median`).
   If a category has no valid amount at all, the overall median is used instead. The
   `amount_imputed` column marks every row that got a filled-in amount.

## Results

| Category | Total (₹) | Count | Mean (₹) |
|---|---:|---:|---:|
| Shopping | 4,998.00 | 2 | 2,499.00 |
| Transport | 3,260.00 | 3 | 1,086.67 |
| Food | 3,120.50 | 3 | 1,040.17 |
| Entertainment | 3,000.00 | 2 | 1,500.00 |
| Utilities | 2,829.00 | 2 | 1,414.50 |
| Health | 2,431.13 | 3 | 810.38 |
| Uncategorized | 150.00 | 1 | 150.00 |
| **All** | **19,788.63** | **16** | **1,236.79** |

Overall statistics (NumPy): median ₹1,099.50, standard deviation ₹697.74, min ₹150, max ₹2,499.

![Category totals](output/category_totals.png)

## Observations

- Cleaning cut the data from **20 to 16 rows**: 3 duplicates (2 exact, 1 hidden by case) and 1 row with no date.
- **3 amounts were imputed**: one missing, one non-numeric and one negative.
- **Shopping is the largest category (₹4,998)**, but half of that is an imputed value. The
  `-350` T-shirt was replaced by the only other Shopping amount (₹2,499 shoes). Without that
  imputation, Transport (₹3,260) would be the largest category.
- Transport, Food and Entertainment are close together, at about ₹3,000–3,260 each.
- Spending is fairly even across categories. The standard deviation (₹698) is about 56% of the mean.
- Without whitespace and case standardisation, `food` and ` food ` would have shown up as
  separate categories. The `Weekly groceries` duplicate would also have been counted twice.

## Testing evidence

`tests/test_expense_analysis.py` has **27 unit tests, and all of them pass**. The full output is in
[`output/test_results.txt`](output/test_results.txt).

**Normal cases (14 tests), run on the real dataset:**
- The dataset has ≥ 12 records, with missing values and duplicates.
- The quality report counts problems correctly (2 duplicates, 1 non-numeric, 1 negative).
- After cleaning, there are no missing values and no duplicates.
- A duplicate hidden by case is removed, and categories are standardised.
- All amounts are positive floats.
- Category-median imputation gives the right value (Health → 810.38).
- Category totals match hand calculations, sum to the cleaned total and are sorted in descending order.
- NumPy summary statistics are correct.
- The full pipeline writes `clean.csv`, `category_totals.csv` and the chart.

**Boundary cases (13 tests):**
- An empty dataset gives no crash, an empty result and a "No data to plot" chart.
- A single record works, with standard deviation set to 0.
- A dataset where every row is a duplicate collapses to 1 row.
- An amount of zero is kept as a valid expense and is not imputed.
- Negative and text amounts are imputed with the category median.
- A category with no valid amount falls back to the overall median.
- When every amount is missing, the rows are dropped.
- An invalid date such as `2026-13-45` is dropped.
- Whitespace-only category and payment values become `Uncategorized` and `Unknown`.
- A very large amount (1e9) is handled.
- A missing input file raises `FileNotFoundError`, and missing columns raise `ValueError`.

## Limitations

- **The dataset is small and made up**, so the results show the method rather than real
  spending habits.
- **Median imputation is weak for small categories.** In a category with only one valid value,
  the imputed amount is just a copy of that value, as with Shopping. It also invents data that
  changes the totals. Dropping those rows, or asking the user for the real amount, would be
  more honest in a real system. The `amount_imputed` flag is there so these rows can be found.
- **Negative amounts are treated as errors.** In real data they could be refunds, which
  should reduce a total instead of being replaced.
- **Duplicate detection only finds exact duplicates after normalisation.** Two different but
  identical purchases on the same day, such as two coffees, would wrongly merge. Near-duplicates
  such as `Groceries` and `Grocery` are not detected.
- **Rows with a missing date are dropped**, which loses a valid amount (₹180 here).
- **Category names are fixed only for case and whitespace.** Spelling variants and synonyms,
  such as `Food` and `Meals`, are not mapped together.
- **Only one date format is supported**: `YYYY-MM-DD`. Other formats are treated as invalid.
- **The currency is assumed to be ₹** for every row. There is no currency conversion.
