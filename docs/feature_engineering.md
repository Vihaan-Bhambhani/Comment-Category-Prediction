# Feature engineering reference

The corrected baseline returns three feature blocks:

1. **52 numeric features** from `src/features.py`;
2. one-hot encoded `race`, `religion` and `gender` categories, with the encoder fitted inside each training fold;
3. **6 cross-fitted post-ID features** from `src/target_encoding.py`.

A fold-local word TF-IDF matrix is appended as the sparse text block.

## Numeric feature groups

### Raw platform and engagement fields
`emoticon_1`, `emoticon_2`, `emoticon_3`, `upvote`, `downvote`, `if_1`, `if_2`, `disability`.

### Time features
`hour`, `day_of_week`, `month`, `year`, `is_weekend`.

### Comment statistics
`comment_len`, `comment_words`, `avg_word_len`, `special_chars`, `special_ratio`, `upper_ratio`, `exclamation_cnt`, `question_cnt`, `sentence_cnt`, `avg_sent_len`, `digit_ratio`, `caps_word_cnt`, `unique_words`, `unique_ratio`, `paragraph_cnt`, `url_cnt`, `long_word_cnt`, `long_word_ratio`, `punct_density`, `repeated_chars`.

### Interaction features
`net_vote`, `total_emoticons`, `vote_product`, `vote_ratio`, `has_sensitive`, `emoticon_any`, `if_product`, `if_sum`, `if_diff`, `sensitive_cnt`, `emot1_ratio`, `emot2_ratio`, `emot3_ratio`, `sensitive_x_len`, `vote_x_len`, `log_comment_len`, `log_words`, `log_upvote`, `log_downvote`.

## Average-length feature definitions

- `avg_word_len` is the mean number of non-whitespace characters across whitespace-delimited tokens. Punctuation attached to a token remains part of that token's length.
- `avg_sent_len` is the word count divided by the heuristic sentence count, where sentence count is punctuation-boundary count plus one. It is a lightweight text statistic, not a linguistic sentence parser.

## Nominal categorical features

The three source columns `race`, `religion` and `gender` are normalized by replacing missing and blank values with `"none"`. They are one-hot encoded using `OneHotEncoder(handle_unknown="ignore")`, fit only on the relevant outer training partition.

Sensitive-topic indicators are derived from the normalized category values:
- a category counts as present when its value is not `"none"`;
- `disability` counts as present when its boolean value is true.

The flags are not derived from integer category codes.

## Post-ID target features

The baseline produces six features:
- `post_log_count`;
- one smoothed rate per target class (`post_class_0_rate` through `post_class_3_rate`);
- `post_label_entropy`.

For outer-training rows, these values are **inner-fold cross-fitted**. For outer validation and test rows, the mapping is fitted using only the corresponding outer-training labels. This allows a row to use information from other comments in the same thread without including its own target label.
