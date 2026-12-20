# Grid model (Asher's density squares/cubes) on the dev datasets

## protocol

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid | 0.542 | 0.601 | 0.483 |
| s1 + TTA | 0.590 | 0.615 | 0.564 |

## full

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid | 0.577 | 0.648 | 0.506 |
| s1 + TTA, 400 pts + nearest neighbour | 0.573 | 0.602 | 0.543 |
| HDBSCAN (all points) | 0.580 | 0.703 | 0.457 |

Mean seconds per full dataset: grid 0.00, HDBSCAN 0.02
