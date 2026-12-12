
## gsm8k
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 227 | 84 | 5 | 6.1 | -1.1 | 217 (96%) | 10 | 0 | 0 |
| 3B | 51 | 49 | 7 | 15.7 | -6.5 | 21 (41%) | 2 | 21 | 7 |
| 7B | 72 | 57 | 9 | 17.5 | -6.2 | 20 (28%) | 14 | 24 | 14 |
| 3B-proj | 137 | 54 | 7 | 12.9 | -4.1 | 91 (66%) | 20 | 21 | 5 |
| 7B-proj | 205 | 60 | 9 | 15.9 | -5.6 | 80 (39%) | 40 | 52 | 33 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 20 (5 new) | 32 (6 new) | 37 (7 new) | 43 (8 new) | 44 (8 new) |
| 15 | 30 (7 new) | 52 (12 new) | 58 (13 new) | 64 (14 new) | 65 (14 new) |
| 20 | 34 (8 new) | 56 (13 new) | 64 (14 new) | 71 (16 new) | 72 (16 new) |
| 30 | 34 (8 new) | 56 (13 new) | 64 (14 new) | 71 (16 new) | 72 (16 new) |
| none | 34 (8 new) | 56 (13 new) | 64 (14 new) | 71 (16 new) | 72 (16 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 45 (8 new) | 55 (12 new) | 58 (13 new) | 59 (13 new) | 59 (13 new) |
| 15 | 56 (11 new) | 65 (14 new) | 69 (15 new) | 70 (15 new) | 70 (15 new) |
| 20 | 57 (12 new) | 66 (15 new) | 71 (16 new) | 72 (16 new) | 72 (16 new) |
| 30 | 57 (12 new) | 66 (15 new) | 71 (16 new) | 72 (16 new) | 72 (16 new) |
| none | 57 (12 new) | 66 (15 new) | 71 (16 new) | 72 (16 new) | 72 (16 new) |

## commonsense_qa
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 19 | 5 | 1 | 20.4 | -0.5 | 19 (100%) | 0 | 0 | 0 |
| 3B | 46 | 6 | 2 | 29.6 | -6.1 | 22 (48%) | 0 | 24 | 0 |
| 7B | 58 | 26 | 10 | 41.7 | -10.0 | 4 (7%) | 1 | 26 | 27 |
| 3B-proj | 63 | 12 | 2 | 22.7 | -5.5 | 34 (54%) | 0 | 27 | 2 |
| 7B-proj | 145 | 26 | 7 | 31.2 | -7.4 | 35 (24%) | 5 | 61 | 44 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 4 (3 new) | 10 (7 new) | 15 (12 new) | 28 (22 new) | 30 (24 new) |
| 15 | 4 (3 new) | 14 (11 new) | 26 (21 new) | 47 (37 new) | 51 (41 new) |
| 20 | 4 (3 new) | 14 (11 new) | 28 (22 new) | 50 (38 new) | 55 (43 new) |
| 30 | 5 (4 new) | 16 (13 new) | 30 (24 new) | 52 (40 new) | 58 (46 new) |
| none | 5 (4 new) | 16 (13 new) | 30 (24 new) | 52 (40 new) | 58 (46 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 25 (18 new) | 41 (31 new) | 45 (34 new) | 51 (40 new) | 51 (40 new) |
| 15 | 27 (20 new) | 45 (35 new) | 50 (39 new) | 56 (44 new) | 56 (44 new) |
| 20 | 27 (20 new) | 46 (35 new) | 52 (40 new) | 57 (45 new) | 57 (45 new) |
| 30 | 27 (20 new) | 47 (36 new) | 53 (41 new) | 58 (46 new) | 58 (46 new) |
| none | 27 (20 new) | 47 (36 new) | 53 (41 new) | 58 (46 new) | 58 (46 new) |

## openbookqa
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 34 | 10 | 1 | 22.1 | -0.8 | 32 (94%) | 2 | 0 | 0 |
| 3B | 46 | 9 | 2 | 27.3 | -8.8 | 14 (30%) | 0 | 32 | 0 |
| 7B | 69 | 23 | 8 | 39.7 | -8.1 | 9 (13%) | 0 | 41 | 19 |
| 3B-proj | 65 | 19 | 2 | 24.0 | -6.2 | 28 (43%) | 1 | 30 | 6 |
| 7B-proj | 156 | 21 | 7 | 31.8 | -6.8 | 55 (35%) | 5 | 76 | 20 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 9 (6 new) | 27 (20 new) | 42 (28 new) | 48 (31 new) | 50 (32 new) |
| 15 | 9 (6 new) | 30 (23 new) | 50 (35 new) | 62 (44 new) | 64 (45 new) |
| 20 | 9 (6 new) | 31 (24 new) | 52 (37 new) | 66 (46 new) | 68 (47 new) |
| 30 | 9 (6 new) | 31 (24 new) | 52 (37 new) | 66 (46 new) | 69 (48 new) |
| none | 9 (6 new) | 31 (24 new) | 52 (37 new) | 66 (46 new) | 69 (48 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 39 (24 new) | 55 (36 new) | 60 (40 new) | 62 (42 new) | 64 (44 new) |
| 15 | 42 (27 new) | 57 (38 new) | 62 (41 new) | 65 (44 new) | 66 (45 new) |
| 20 | 42 (27 new) | 57 (38 new) | 62 (41 new) | 65 (44 new) | 66 (45 new) |
| 30 | 42 (27 new) | 57 (38 new) | 62 (41 new) | 65 (44 new) | 66 (45 new) |
| none | 42 (27 new) | 57 (38 new) | 62 (41 new) | 65 (44 new) | 66 (45 new) |

## linear_cot
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 22 | 55 | 2 | 4.2 | -0.9 | 22 (100%) | 0 | 0 | 0 |
| 3B | 14 | 40 | 3 | 7.0 | -3.6 | 12 (86%) | 0 | 2 | 0 |
| 7B | 3 | 21 | 4 | 19.0 | -5.6 | 2 (67%) | 0 | 1 | 0 |
| 3B-proj | 40 | 43 | 3 | 9.8 | -3.5 | 32 (80%) | 1 | 7 | 0 |
| 7B-proj | 10 | 34 | 4 | 11.8 | -3.5 | 9 (90%) | 0 | 1 | 0 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 2 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| 15 | 2 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| 20 | 2 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| 30 | 2 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| none | 2 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| 15 | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| 20 | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| 30 | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |
| none | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) | 3 (1 new) |

## Worst-margin tokens of failing 7B gsm8k traces (top 15)
'<|im_end|>':15, ' Answer':4, '0':3, '.\n':2, 'First':2, ' $':2, '3':2, '9':2, ' has':1, ' from':1, 'ban':1, ' buys':1, ' So':1, ' distance':1, '7':1
