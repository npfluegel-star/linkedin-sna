# Cohort network — REAL edges from merged exports

> Every edge here is observed (a participant listing a real connection), not inferred. Entity resolution is by LinkedIn profile URL where available.


**Participants:** 4  ·  **Unique people:** 35  ·  **Real edges:** 63


**Confirmed ties among participants:** 4 (cohort density 0.6667)


**Resolution:** 65 contacts matched by profile URL, 0 by name+company (lower confidence).


**Overlap rate:** 54% of people are known by ≥2 participants.


## People the cohort collectively knows (real shared connections)


| Person | Known by N participants |
|---|---|
| Person 01 | 4 |
| Person 15 | 4 |
| Person 05 | 3 |
| Person 09 | 3 |
| Person 14 | 3 |
| Person 22 | 3 |
| Person 38 | 3 |
| Person 06 | 3 |
| Person 26 | 3 |
| Person 08 | 2 |
| Person 10 | 2 |
| Person 20 | 2 |
| Person 33 | 2 |
| Person 37 | 2 |
| Person 07 | 2 |


## Brokers (highest betweenness among shared contacts)


| Person | Betweenness |
|---|---|
| Person 01 | 0.0084 |
| Person 05 | 0.0084 |
| Person 14 | 0.0084 |
| Person 15 | 0.0084 |
| Person 38 | 0.0084 |
| Person 06 | 0.0049 |
| Person 07 | 0.0049 |
| Person 17 | 0.0049 |
| Person 26 | 0.0049 |
| Person 09 | 0.0034 |


## Equity & belonging

- Network-size inequality (Gini of each participant's connection count): **0.0346**.
- Cohort-embeddedness inequality (Gini of ties to other participants): **0.1875**.
- **Isolated participants** (no confirmed tie to anyone else in the cohort — a belonging/retention flag): 0


## Homophily (do ties stay within groups?)

E–I index ∈ [−1, +1]: −1 = ties stay within the same group (homophilous), +1 = ties cross groups. Requires the attribute survey.


| Attribute | Within-group ties | Cross-group ties | E–I |
|---|---|---|---|
| grad_year | 1 | 3 | 0.5 |
| major | 1 | 3 | 0.5 |
| clubs | 3 | 1 | -0.5 |


## How to grow this

- Add one folder per participant under the cohort dir + their profile URL in `participants.json`. Re-run. Each new export multiplies the observable edges.

