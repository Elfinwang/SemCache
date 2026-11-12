# Base queries and variant snapshots

`movie/` and `20ng/` each contain `base_queries.csv` and a `variants/` directory. A variant file is named after its base query ID (for example, `movie/variants/M01.csv`). Each row records the variant text, its six-category design label, and its fit/validation/test role.

Each dataset has 20 base queries and 1,000 variants. The public experiment CLI reads `base_queries.csv` by default and generates new variants from its current FT documents.