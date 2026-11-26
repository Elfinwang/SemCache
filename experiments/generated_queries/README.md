# Generated question rewordings (Movie reviews)

## What this is

We have 5 original yes/no questions about movie reviews, for example *"Does the review express an overall positive opinion of the movie?"*. To train the caching model, we need many **rewordings** of each question. An AI model (Qwen3-30B, run locally) writes them.

This folder holds three sets of rewordings, each made a different way. Each set has 26 rewordings per original question (130 in total). The AI also answered every rewording yes/no on each training review.

## The three files

| File | How the rewordings were made |
|---|---|
| `simple_queries.csv` | **Simple:** short, plain rewordings that change one thing |
| `standard_extra_queries.csv` | **Standard:** the original Week 11 generator |
| `hard_queries.csv` | **Almost the same:** copy the original question and change one small detail |

## What each column means

| Column | Meaning |
|---|---|
| `base_id`, `base_question` | The original question |
| `generator` | Which method made it |
| `category` | The kind of rewording we asked for (same meaning, opposite, unrelated, …) |
| `question` | The rewording |
| `what_changed` | "Almost the same" only: the AI's note on what it changed |
| `similarity_to_base` | How similar it looks to the original (0 to 1) |
| `share_yes` | Share of training reviews where the AI answered "yes" |
| `agrees_with_base` | Share of training reviews where it got the **same answer as the original**. Above 0.9 means it's practically a copy |
| `n_reviews` | Number of training reviews answered (206) |

## Comparison

| | Simple | Standard | Almost the same |
|---|---|---|---|
| Average length (original questions: 8 words) | **8 words** | 15 words | 11 words |
| Practically copies (same answer on > 90% of reviews) | 19% | 28% | **45%** |
| AI requests to label them | **2,006** | 3,946 | — |

## Results
- **Simple rewordings train the model as well as standard ones** on neutral test questions, while being half the length and half the labelling cost.
- **"Almost the same" rewordings make the model worse:** clearly, in all 3 training runs. Almost half of them are practically copies of the original, and many are near-duplicates of each other ("…for its story?", "…for its direction?").

## How the simple set was made

For each original question and each kind of rewording, we asked the AI for 12 candidates, using this instruction (example: opposites):
```
Write 12 short yes/no questions about a movie review. Each question asks the opposite of BASE: a review that is a YES for BASE is a NO for it.
BASE: Does the review express an overall positive opinion of the movie?
Rules: ask one thing. Use at most 16 words. Change only one thing from BASE. Use plain everyday words. Do not use the words and, or, but, unless, although, though, while, whereas, except, if, because. No parentheses, lists, colons or semicolons. End with one question mark.
Return ONLY a JSON array of strings.
```
For other kinds, only the second sentence changes:
- same meaning: *asks exactly the same thing as BASE in other words*
- narrower: *asks a more specific version of BASE: fewer reviews are a YES*
- broader: *asks a more general version of BASE: more reviews are a YES*
- stronger / weaker: *asks whether it holds strongly / at least a little (add one word such as very / somewhat)*
- unrelated: *asks about a different property of the review than BASE does*

We kept 26 per question: 5 same meaning, 5 opposite, 4 narrower, 4 broader, 2 stronger, 2 weaker, 4 unrelated.

A candidate was thrown out if it was more than 5 words longer than the original, had extra punctuation, or added a complicating word (*and, or, but, if, because, very, overall, mainly, explicitly, …*) that the original didn't have.

## How the other two sets were made
- **Standard:** Yiyan's existing Week 11 prompt, which also shows the AI 8 example reviews and asks for rewordings whose "yes" reviews differ as much as possible.
- **Almost the same:** the AI was asked to keep almost all of the original wording and change exactly one detail, so the answer changes on some reviews but not most. It sometimes just repeated the original question; asking again and telling it to avoid the original fixed that.

## Rules for all three sets
- Rewordings identical or nearly identical to a test question were thrown out, so the model never trains on test questions.
- The simple set was chosen without looking at the AI's answers.

## Known issues
Some simple rewordings have the wrong kind label: for example, "Does the review highlight the acting or performances?" is labelled as the *opposite* of "Does the review praise the acting or performances?". A few are ungrammatical ("Does the review very praise the movie's direction?").
