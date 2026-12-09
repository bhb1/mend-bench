# Agent outputs, in your STEP frame

Fable 5.2's outputs from job `phys-fable-v1` (synthetic breaks of your parts), moved into the
coordinate frame of your `PART*_WEAK.step` / `PART*_STRONG.step` files so they open in place next to
them.

| File | What it is |
|---|---|
| `fable_restored.step` | Fable's rebuild of the original (weak) part from the scanned fragments |
| `fable_reinforced.step` | Fable's strengthened replacement |
| `fable_loads.json` | The supports and loads Fable inferred (region centres, axes and forces moved into your frame) |
| `fable_diagnosis.json` | Where and why Fable thinks the part failed |

Agents work in a frame of their own choosing. Each restored part was aligned to your weak STEP with the
verifier's registration, and the same rigid transform was applied to the reinforced part and the loads.
Overlap of the aligned restored part with your weak part (IoU): bracket 0.995, hook 0.979, flange 0.993.

The untouched originals, in the agent's own frame, are in
`jobs/phys-fable-v1/<trial>/verifier/agent_output/`.
