## Day 1 — Jul 19 — Forward pass
Built: MLP forward pass, NumPy, from scratch
Bug found: reshape(-1,1) collapsed the batch dimension —
  batch of 100 became one 400-feature "sample"
Fix: guarded reshape, only flatten true 1D input
Bug found: weights regenerated every forward() call —
  wasn't testing one network, was testing 3 random ones
Fix: init once outside forward(), pass as defaults
Fix: softmax has no max-subtraction — overflows
  past ~logit 800, haven't hit it yet by luck but fixed it
Insight: this is the same range/precision tradeoff behind
  FP32 vs BF16 — today's bug is Week 4's topic in miniature
