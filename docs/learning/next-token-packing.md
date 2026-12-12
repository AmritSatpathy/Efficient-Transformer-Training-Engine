# Next-token packing

Suppose `·` is the end-of-document token, `_` is padding, and context length is four. The stream `a b · c d · f` yields the examples below.

| Input | Target | Scored count |
| --- | --- | --- |
| `a b · c` | `b · c d` | 4 |
| `d · f _` | `· f -100 -100` | 2 |

The two windows read five tokens each and share one token at their boundary. Each adjacent pair in the stream contributes one target. Since the loss treats `-100` as ignored, the token-weighted mean divides the total loss by six. Later training code can sum per-window losses before normalization to account for a shorter final window.
