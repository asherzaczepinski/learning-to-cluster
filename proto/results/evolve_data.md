# Asher's evolving DATA, version 1: DEV data

Data genomes (datagen.py) evolve: fitness = dev half A after a 12-min fine-tune of s1 on that data; population
8, best half survives, 4 generations. Control = s1's own recipe, same fine-tune. Final: 60-min fine-tunes
scored on dev half B (never used by evolution).

- s1 without fine-tuning: dev A 0.614
- control recipe, 12 min: dev A 0.610
- best evolved data, 12 min: dev A 0.625
- **held-out half B, 60-min fine-tunes: evolved data 0.540 (2-D 0.666, higher-D 0.414) vs control data 0.556 (2-D 0.666, higher-D 0.446)**

Champion data: mix 100% | high-D share 40% | noise 0.00 many_kmax 30 nested_ratio 6.0
