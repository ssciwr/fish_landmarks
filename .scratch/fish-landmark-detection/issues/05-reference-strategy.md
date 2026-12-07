# Reference strategy: fixed atlas, nearest, user

Status: resolved
Type: grilling
Blocked by: 01, 03

## Question

How should the three reference modes be built and selected?

- **Fixed (b):** which labelled frames become references, how many per view, and how are they stored/shipped?
- **Nearest (c):** how does the CLI rank candidate references (image similarity, feature match count, stage/scale prior), and how many does it try?
- **User (d):** what exactly must the user supply (image + landmark file), and how is it validated?
- How is scale/orientation/stage mismatch handled before matching?
- What happens when no reference is plausible: reject, best-effort, or ask for a reference?

Deliverable: a decision recorded on this ticket, plus the CLI flag surface for the modes.

## Answer

**Dropped from v1 (2026-12-03).** The shipped path is the **reference-free
direct heatmap** (pretrained HRNet-W32 on target-fish crops, ticket 30/34), so
the CLI has no `--reference-mode`, `--reference`, or atlas bundle in v1. The
fixed/nearest/user selectors remain in `experiments/references.py` for the
parked matcher routes and are not a shipped dependency. Revisit only if the
direct detector is replaced by a matcher.
