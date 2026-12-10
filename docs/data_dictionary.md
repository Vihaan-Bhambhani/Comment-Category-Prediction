# Data dictionary

Descriptions below follow the competition's project description. The dataset description does not disclose the semantic meaning of the four target classes or the two internal feature fields.

| Column | Description |
|---|---|
| `created_date` | Date and time when the comment was posted |
| `post_id` | Identifier linking the comment to a discussion thread or parent post |
| `emoticon_1` | Indicator/count for symbols from the first internal emoticon group |
| `emoticon_2` | Indicator/count for symbols from the second internal emoticon group |
| `emoticon_3` | Indicator/count for symbols from the third internal emoticon group |
| `upvote` | Number of positive reactions received by the comment |
| `downvote` | Number of negative reactions received by the comment |
| `if_1` | Internal platform feature whose meaning is not disclosed |
| `if_2` | Internal platform feature whose meaning is not disclosed |
| `race` | Indicator describing whether the system detected references to a specific group identity |
| `religion` | Indicator describing whether the system detected references to a belief-related topic |
| `gender` | Indicator describing whether the system detected references to a gender-related topic |
| `disability` | Indicator describing whether the system detected references to an ability-related topic |
| `comment` | Raw text content of the comment |
| `label` | Target: final category assigned to the comment; four integer classes |

`label` is present only in `train.csv`. The test file contains the same feature columns without the target. `sample_submission.csv` provides the competition's output schema (`ID`, `label`).

The original source describes emoticon columns as indicators but the supplied CSV stores numeric counts; the project preserves the values as numeric features rather than inferring a stricter binary interpretation.
