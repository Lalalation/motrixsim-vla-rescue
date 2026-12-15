# Failure attribution: policy vs scripted expert

Reference point is the centre of the yellow block (the grasp target). Attach radius = 3 cm (the simulator only attaches a block inside it).

## Scripted expert (data/datasets/v2)

| metric | value |
| --- | --- |
| episodes | 139 |
| min EE->yellow xy distance, median | 1.4 mm |
| min EE->yellow xy distance, p95 | 1.7 mm |
| min EE->yellow 3-D distance, median | 2.7 mm |
| lowest EE z, median | 0.419 m |
| episodes entering 3 cm | 100 % |
| control steps to enter 3 cm, median | 11 / 150 |

## Evaluated policies

| run | eps | success | grasp | place | median min-dist | p90 | <=3 cm | <=5 cm | lowest EE z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| big70 | 20 | 5% | 75% | 5% | 78 mm | 129 mm | 45% | 50% | 0.410 m |
| minivla | 20 | 10% | 60% | 10% | 63 mm | 170 mm | 35% | 45% | 0.410 m |
| pi0_lora_r32 | 20 | 0% | 20% | 0% | 86 mm | 127 mm | 20% | 25% | 0.409 m |
| smolvla_seed5100 | 20 | 0% | 0% | 0% | 77 mm | 140 mm | 30% | 40% | 0.418 m |
| smolvla_smoke | 1 | 0% | 100% | 0% | 217 mm | 217 mm | 0% | 0% | 0.408 m |
| smolvla_zeroshot | 20 | 0% | 0% | 0% | 137 mm | 258 mm | 0% | 20% | 0.623 m |
| v2 | 20 | 10% | 55% | 10% | 92 mm | 131 mm | 30% | 45% | 0.408 m |
| v3 | 20 | 5% | 70% | 5% | 52 mm | 160 mm | 50% | 60% | 0.408 m |

Distance columns use only episodes whose yellow block was never moved (the final pose then equals the initial one, so the distance is exact); the per-run counts are in parentheses: big70 16/20, minivla 17/20, pi0_lora_r32 20/20, smolvla_seed5100 20/20, smolvla_smoke 1/1, smolvla_zeroshot 20/20, v2 15/20, v3 15/20.

## Failure categories

| run | never_approached | near_miss | in_position_no_grasp | grasped_but_no_placement | stacked_but_not_credited | success |
| --- | --- | --- | --- | --- | --- | --- |
| big70 | 4 | 0 | 1 | 14 | 0 | 1 |
| minivla | 6 | 1 | 1 | 10 | 0 | 2 |
| pi0_lora_r32 | 12 | 1 | 3 | 4 | 0 | 0 |
| smolvla_seed5100 | 12 | 2 | 6 | 0 | 0 | 0 |
| smolvla_smoke | 0 | 0 | 0 | 1 | 0 | 0 |
| smolvla_zeroshot | 16 | 4 | 0 | 0 | 0 | 0 |
| v2 | 7 | 2 | 0 | 9 | 0 | 2 |
| v3 | 5 | 1 | 0 | 13 | 0 | 1 |
