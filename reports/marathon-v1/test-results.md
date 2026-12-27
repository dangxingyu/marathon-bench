# Marathon v1 test results

Nano class, Chronicle v4, two official parents per track (seeds 42 and 2026), runs from `test-run-manifest.json`; every receipt passed `audit_receipts.py`.

## Marathon score (mean test BPB; lower is better)

| baseline | weekly s42 | weekly s2026 | daily s42 | daily s2026 |
|---|---|---|---|---|
| frozen | 1.5979 | 1.5981 | 1.5865 | 1.5909 |
| naive | 1.5001 | 1.4994 | 1.5152 | 1.5188 |
| replay | 1.4804 | 1.4797 | 1.5048 | 1.5080 |

## Paired comparisons on the test half (compare(): mean difference, 95% block-bootstrap interval, win)

| track | candidate vs reference | s42 | s2026 | track-level verdict (both seeds must win) |
|---|---|---|---|---|
| weekly | naive vs frozen | -0.0978 [-0.1036, -0.0920] win | -0.0987 [-0.1045, -0.0930] win | win |
| weekly | replay vs naive | -0.0197 [-0.0209, -0.0185] win | -0.0197 [-0.0209, -0.0186] win | win |
| weekly | replay vs frozen | -0.1175 [-0.1245, -0.1106] win | -0.1184 [-0.1253, -0.1116] win | win |
| daily | naive vs frozen | -0.0712 [-0.0762, -0.0657] win | -0.0721 [-0.0769, -0.0667] win | win |
| daily | replay vs naive | -0.0104 [-0.0111, -0.0099] win | -0.0108 [-0.0115, -0.0101] win | win |
| daily | replay vs frozen | -0.0817 [-0.0872, -0.0757] win | -0.0829 [-0.0883, -0.0769] win | win |

## Sensitivity: weekly without the 8 weeks exposed to the daily diagnostic (2023-11-06 .. 2023-12-25)

| candidate vs reference | s42 | s2026 |
|---|---|---|
| naive vs frozen | -0.0979 [-0.1039, -0.0917] win | -0.0988 [-0.1049, -0.0927] win |
| replay vs naive | -0.0197 [-0.0211, -0.0185] win | -0.0197 [-0.0210, -0.0186] win |
| replay vs frozen | -0.1177 [-0.1250, -0.1102] win | -0.1185 [-0.1258, -0.1113] win |

Test periods: weekly 131, daily 366; sensitivity drops 8 weekly periods.
