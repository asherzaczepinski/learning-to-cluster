# Grid model (Asher's density squares/cubes) on the dev datasets

## protocol

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid | 0.563 | 0.632 | 0.494 |
| s1 + TTA | 0.590 | 0.615 | 0.564 |

## full

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid | 0.573 | 0.662 | 0.484 |
| s1 + TTA, 400 pts + nearest neighbour | 0.573 | 0.602 | 0.543 |
| HDBSCAN (all points) | 0.581 | 0.704 | 0.457 |

Mean seconds per full dataset: grid 0.02, HDBSCAN 0.02
