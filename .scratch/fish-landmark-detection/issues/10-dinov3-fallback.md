# DINOv3 dense_sparse_matching fallback

Status: resolved
Type: task
Blocked by: 08, 09

## Question

Only if LightGlue (zero-shot and fine-tuned) and RoMa all fail: does DINOv3 `dense_sparse_matching` meet the bar?

Evaluate against the same references and protocol. Review the DINOv3 licence before making it a shipped dependency, and record whether it is acceptable for the CLI. Report the result and final approach recommendation.

## Answer

**Out of scope (ticket 35, 2026-12-03).** The acceptance target was revised to
~15 µm after tickets 30/34 bounded the direct-heatmap ceiling, and model tuning
stopped. The DINOv2 matcher (ticket 33) and HardNet (ticket 31) already covered
the reference-matching family; DINOv3's custom non-OSI licence and lack of pose
init made it the last resort, not a CLI candidate. No DINOv3 run was performed.
