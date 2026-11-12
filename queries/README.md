# Shareable base queries and variant snapshots

`movie/` and `20ng/` each contain `base_queries.csv` and a `variants/`
directory. A variant file is named after its base query ID (for example,
`movie/variants/M01.csv`). Each row records the variant text, its six-category
design label, and its fit/validation/test role. These files contain no
documents, LLM answers, model weights, or experimental results.

The variants are snapshots from the earlier 20-base, 50-variant experiments:
`joint_movie_sf2000_20base_50variant` and
`joint_20ng_2000_20base_50variant`. Each dataset has 20 base queries and
1,000 variants. The exported metadata describes intended query relations;
it does not certify that two questions have equivalent answers.

The public experiment CLI reads `base_queries.csv` by default and generates
new variants from its current FT documents. It does **not** silently load
these frozen snapshots. Consequently, a new run may produce different
queries. To reproduce a specific earlier experiment, preserve its complete
run manifest and label cache as well as these query texts outside Git.
