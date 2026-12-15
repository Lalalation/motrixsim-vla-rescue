# Rubric audit - is the `place` gate too strict?

Gate: |dx|,|dy| < 21 mm, |dz| < 13 mm, after release, held for 3 consecutive ticks (0.3 s).

## 1. Margin on a correct demonstration (139 expert episodes)

| metric | value |
| --- | --- |
| xy error median / p95 / max | 2.00 / 17.92 / 48.03 mm |
| z error median / p95 / max | 0.02 / 0.04 / 42.00 mm |
| stack height (z_target - z_base) median | 42.0 mm |
| tolerance / median error of a correct stack | 11x xy, 780x z |
| expert episodes still passing the gate at the final frame | 99% (2 drifted after credit) |

## 2. False negatives / positives

| run | eps | success | place stage | geometrically stacked | `place` false negatives | false positives |
| --- | --- | --- | --- | --- | --- | --- |
| big70 | 20 | 1 | 1 | 1 | 0 | 0 |
| minivla | 20 | 2 | 2 | 2 | 0 | 0 |
| pi0_lora_r32 | 20 | 0 | 0 | 0 | 0 | 0 |
| smolvla_seed5100 | 20 | 0 | 0 | 0 | 0 | 0 |
| smolvla_smoke | 1 | 0 | 0 | 0 | 0 | 0 |
| smolvla_zeroshot | 20 | 0 | 0 | 0 | 0 | 0 |
| v2 | 20 | 2 | 2 | 2 | 0 | 0 |
| v3 | 20 | 1 | 1 | 1 | 0 | 0 |

## 3. What would a looser gate buy?

Extra episodes that pass the geometric check but are still failures:

| run | at 1.0x | at 1.5x | at 2.0x | at 3.0x |
| --- | --- | --- | --- | --- |
| big70 | 0 | 0 | 0 | 1 |
| minivla | 0 | 0 | 1 | 1 |
| pi0_lora_r32 | 0 | 0 | 0 | 0 |
| smolvla_seed5100 | 0 | 0 | 0 | 0 |
| smolvla_smoke | 0 | 0 | 0 | 0 |
| smolvla_zeroshot | 0 | 0 | 0 | 0 |
| v2 | 0 | 0 | 0 | 0 |
| v3 | 0 | 0 | 0 | 2 |

## 4. Where the grasped-but-not-placed rollouts actually end up

| run | n | median xy error | median z error | within a 2x-wide gate |
| --- | --- | --- | --- | --- |
| big70 | 14 | 97 mm | 61 mm | 0 |
| minivla | 10 | 143 mm | 115 mm | 1 |
| pi0_lora_r32 | 4 | 254 mm | 42 mm | 0 |
| smolvla_smoke | 1 | 299 mm | 42 mm | 0 |
| v2 | 9 | 246 mm | 42 mm | 0 |
| v3 | 13 | 132 mm | 43 mm | 0 |

## Verdict

- False negatives across 141 evaluated episodes: **0**. The `place` gate never refused credit to a rollout that had physically stacked the blocks, so it is not what turns successes into failures.
- Doubling both tolerances would add at most 1 successes in any single run (big70: 0, minivla: 1, pi0_lora_r32: 0, smolvla_seed5100: 0, smolvla_smoke: 0, smolvla_zeroshot: 0, v2: 0, v3: 0).
- On a correct demonstration the stack lands within 2.0 mm (median) of the tolerance centre, i.e. the gate has ~11x headroom for xy and ~780x for z. The rubric is calibrated for a competent controller, not tightened beyond the reference behaviour.
- The rollouts that failed the `place` stage after a successful grasp missed the target by 10-30 cm, which is an order of magnitude outside the tolerance: the bottleneck is placement accuracy, not the threshold.
