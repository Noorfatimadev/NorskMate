# Compute estimate (as of 4 Oct 2026)

**Measured throughput.** Megatron `checkpoints/progress.txt` of the 800M scaling run (4×H200, FSDP2, seq 4096, GBS 128):
326–332 TFLOP/s/GPU per job. 400M: 296. Smaller models: 180–250.

**Budget → FLOPs.** C = 2,000 GPU-h × 3,600 s × 330e12 FLOP/s ≈ **2.4e21 FLOPs** (pre-training line of the D2 budget).

**N and D from C ≈ 6ND with D = rN** → N = sqrt(C / 6r):

| r = D/N | N | D | Norwegian tokens at 55 % |
| --- | --- | --- | --- |
| 10 | 6.3B | 63B | 35B |
| 20 | 4.5B | 89B | 49B |
| 40 | 3.2B | 126B | 69B |

Treat these as an **upper bound**: Megatron's FLOP count includes attention, so 6ND overstates what fits, and throughput
must be re-measured at the production size. Unique Norwegian tokens available: 33.6B (see data_inventory), i.e. ~1.5 epochs at r = 20.

**GPU-hours used so far** (`sacct`, since 25 Sep):

| What | GPU-h |
| --- | --- |
| Scaling training (33 jobs) | 132 |
| Scaling checkpoint evaluation (84 jobs) | 6 |
| 4 Oct prep (noorfa: lm-eval + conversions) | ~0.3 (+46 CPU-h for HPLT stats) |

D2 planned 100 GPU-h for scaling; check with `cost -d` which runs count against the budget period.

Yes, fortunatly some of those 132+6 hours were run while compute was still free, so consumed budget in current period is about 73 GPU hours and below budget.
