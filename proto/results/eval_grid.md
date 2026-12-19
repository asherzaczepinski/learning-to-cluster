# Grid model (Asher's density squares/cubes) on the dev datasets

## protocol

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid | 0.569 | 0.633 | 0.505 |
| s1 + TTA | 0.590 | 0.615 | 0.564 |

## full

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid | 0.575 | 0.655 | 0.495 |
| s1 + TTA, 400 pts + nearest neighbour | 0.573 | 0.602 | 0.543 |
| HDBSCAN (all points) | 0.580 | 0.703 | 0.457 |

Mean seconds per full dataset: grid 0.01, HDBSCAN 0.06
