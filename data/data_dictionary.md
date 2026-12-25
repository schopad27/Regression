# Data dictionary: Housing.csv

545 rows, 13 columns, no missing values, no duplicate rows.
Target: `price` (regression).

Meanings are inferred from column names. Confirm them, along with the currency and area unit.

## Numeric columns

| Column | Role | Meaning | Min | Median | Max | Preparation |
|---|---|---|---|---|---|---|
| price | Target | Sale price (currency not stated) | 1,750,000 | 4,340,000 | 13,300,000 | Right-skewed; test log1p |
| area | Feature | Property area (unit not stated, likely sq ft) | 1,650 | 4,600 | 16,200 | Right-skewed; test log1p, scale for linear models |
| bedrooms | Feature | Number of bedrooms | 1 | 3 | 6 | Keep numeric |
| bathrooms | Feature | Number of bathrooms | 1 | 1 | 4 | Keep numeric |
| stories | Feature | Number of floors | 1 | 2 | 4 | Keep numeric |
| parking | Feature | Number of parking spaces | 0 | 0 | 3 | Keep numeric |

## Categorical columns

| Column | Meaning | Values (row count) | Encoding |
|---|---|---|---|
| mainroad | Faces or connects to a main road | yes (468), no (77) | 0/1 |
| guestroom | Has a guest room | yes (97), no (448) | 0/1 |
| basement | Has a basement | yes (191), no (354) | 0/1 |
| hotwaterheating | Has hot water heating | yes (25), no (520) | 0/1; rare "yes" |
| airconditioning | Has air conditioning | yes (172), no (373) | 0/1 |
| prefarea | In a preferred area | yes (128), no (417) | 0/1 |
| furnishingstatus | Furnishing level | unfurnished (178), semi-furnished (227), furnished (140) | Ordinal, in this order |

## Validation rules (suggested)

- `price` and `area` must be greater than 0.
- `bedrooms`, `bathrooms` and `stories` must be whole numbers of at least 1.
- `parking` must be a whole number of at least 0.
- Categorical columns must contain only the values listed above. Flag anything new.
