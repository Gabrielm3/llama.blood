# INK-M2a: the end-to-end parity gate fails as written

Status on 2026-12-27: every other M2a check passes. This gate needs a decision before anyone calls the forward pass
equal to the reference. We did not change the limits.

## Command

```bash
modal run bench/modal_inkling.py::ours --stages parity
modal run bench/modal_inkling.py::check --modes sublayers,teacher,greedy
```

## Result

| Check | Limit | Ours against vLLM | vLLM against itself |
|---|---|---|---|
| Mean KL, 2,048 teacher-forced positions | 0.002 | 0.0220 | 0.0207 |
| p99 KL | 0.02 | 0.183 | 0.186 |
| Same top token | 99% | 94.8% | 94.1% |
| Greedy texts that are identical | none differ above a margin of 0.10 | 2 of 22, 14 differ above it | 1 of 20, 13 differ above it |
| Loss on the text | none | 1.6796 | 1.6878 (prompt path), 1.6925 (decode path) |

KL is the KL divergence, which measures how far apart two sets of token probabilities are. "vLLM against itself"
compares its prompt path with its decode path for the KL rows, and single requests with batches of 4 for the greedy row.

## Cause

vLLM rounds each attention weight to 16 bits before it multiplies the values, so its result depends on how it splits the
keys. It splits them in one way for prompts and in another way for decoding. The experts then round their inputs to 4
bits, which turns a tiny difference into a different code. A layer enlarges a small difference about 40 times.

Given the reference's own inputs, each of our 48 visits matches it: the worst relative error is 0.0026, and the limit
is 0.005. So the difference comes from the amplification between layers, and no single sublayer is wrong by more than that.

## Next test that can tell the two explanations apart

1. Replace the fixed limits with the noise of the reference, for example: our mean KL is at most 1.1 times the KL of the
   reference against itself. Today that ratio is 1.06.
2. Or copy the key split and the partial sums of vLLM's prompt path bit for bit in a test build. If the KL then falls
   below 0.002, the cause above is proven. That path is slower and gives up the exact match between shared and private
   prefixes, so it is only a test.
3. In either case, run the text quality tasks of plan section 5.2, item 4.
