
## gsm8k
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 225 | 84 | 4 | 5.8 | -1.2 | 217 (96%) | 8 | 0 | 0 |
| 3B | 57 | 49 | 7 | 15.7 | -6.6 | 19 (33%) | 2 | 27 | 9 |
| 7B | 75 | 57 | 9 | 17.4 | -6.4 | 18 (24%) | 15 | 27 | 15 |
| 3B-proj | 114 | 15 | 4 | 26.0 | -4.4 | 77 (68%) | 3 | 32 | 2 |
| 7B-proj | 122 | 26 | 4 | 20.2 | -5.1 | 76 (62%) | 6 | 35 | 5 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 18 (1 new) | 34 (3 new) | 39 (3 new) | 45 (5 new) | 45 (5 new) |
| 15 | 30 (5 new) | 56 (12 new) | 63 (12 new) | 69 (14 new) | 69 (14 new) |
| 20 | 33 (6 new) | 59 (13 new) | 68 (13 new) | 75 (16 new) | 75 (16 new) |
| 30 | 33 (6 new) | 59 (13 new) | 68 (13 new) | 75 (16 new) | 75 (16 new) |
| none | 33 (6 new) | 59 (13 new) | 68 (13 new) | 75 (16 new) | 75 (16 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 61 (12 new) | 71 (15 new) | 73 (15 new) | 74 (15 new) | 75 (16 new) |
| 15 | 61 (12 new) | 71 (15 new) | 73 (15 new) | 74 (15 new) | 75 (16 new) |
| 20 | 61 (12 new) | 71 (15 new) | 73 (15 new) | 74 (15 new) | 75 (16 new) |
| 30 | 61 (12 new) | 71 (15 new) | 73 (15 new) | 74 (15 new) | 75 (16 new) |
| none | 61 (12 new) | 71 (15 new) | 73 (15 new) | 74 (15 new) | 75 (16 new) |

## commonsense_qa
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 21 | 5 | 1 | 21.2 | -0.6 | 21 (100%) | 0 | 0 | 0 |
| 3B | 46 | 6 | 2 | 30.6 | -6.7 | 21 (46%) | 0 | 25 | 0 |
| 7B | 58 | 26 | 10 | 41.7 | -10.1 | 4 (7%) | 1 | 26 | 27 |
| 3B-proj | 42 | 5 | 2 | 30.3 | -4.4 | 26 (62%) | 0 | 16 | 0 |
| 7B-proj | 101 | 13 | 2 | 33.1 | -6.0 | 53 (52%) | 1 | 39 | 8 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 4 (2 new) | 10 (6 new) | 14 (10 new) | 28 (20 new) | 30 (22 new) |
| 15 | 4 (2 new) | 14 (10 new) | 25 (19 new) | 47 (35 new) | 51 (39 new) |
| 20 | 4 (2 new) | 14 (10 new) | 26 (20 new) | 50 (36 new) | 55 (41 new) |
| 30 | 5 (3 new) | 16 (12 new) | 28 (22 new) | 52 (38 new) | 58 (44 new) |
| none | 5 (3 new) | 16 (12 new) | 28 (22 new) | 52 (38 new) | 58 (44 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 40 (28 new) | 47 (34 new) | 53 (39 new) | 58 (44 new) | 58 (44 new) |
| 15 | 40 (28 new) | 47 (34 new) | 53 (39 new) | 58 (44 new) | 58 (44 new) |
| 20 | 40 (28 new) | 47 (34 new) | 53 (39 new) | 58 (44 new) | 58 (44 new) |
| 30 | 40 (28 new) | 47 (34 new) | 53 (39 new) | 58 (44 new) | 58 (44 new) |
| none | 40 (28 new) | 47 (34 new) | 53 (39 new) | 58 (44 new) | 58 (44 new) |

## openbookqa
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 29 | 8 | 1 | 25.7 | -0.8 | 27 (93%) | 2 | 0 | 0 |
| 3B | 45 | 9 | 2 | 27.5 | -9.3 | 15 (33%) | 0 | 30 | 0 |
| 7B | 66 | 24 | 8 | 39.3 | -8.1 | 9 (14%) | 0 | 38 | 19 |
| 3B-proj | 45 | 9 | 2 | 25.6 | -5.0 | 25 (56%) | 0 | 20 | 0 |
| 7B-proj | 109 | 14 | 4 | 33.1 | -5.5 | 62 (57%) | 2 | 38 | 7 |

7B traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 9 (7 new) | 27 (20 new) | 40 (28 new) | 45 (31 new) | 47 (32 new) |
| 15 | 9 (7 new) | 31 (23 new) | 47 (34 new) | 58 (43 new) | 60 (44 new) |
| 20 | 9 (7 new) | 32 (24 new) | 50 (37 new) | 63 (46 new) | 65 (47 new) |
| 30 | 9 (7 new) | 32 (24 new) | 50 (37 new) | 63 (46 new) | 66 (48 new) |
| none | 9 (7 new) | 32 (24 new) | 50 (37 new) | 63 (46 new) | 66 (48 new) |

7B-proj traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by a passing own sample):
| max_bifs \ min_margin | -6 | -8 | -10 | -15 | none |
|---|---|---|---|---|---|
| 10 | 45 (29 new) | 57 (39 new) | 59 (41 new) | 62 (44 new) | 62 (44 new) |
| 15 | 46 (30 new) | 58 (40 new) | 60 (42 new) | 63 (45 new) | 63 (45 new) |
| 20 | 46 (30 new) | 58 (40 new) | 60 (42 new) | 63 (45 new) | 63 (45 new) |
| 30 | 46 (30 new) | 58 (40 new) | 60 (42 new) | 63 (45 new) | 63 (45 new) |
| none | 46 (30 new) | 58 (40 new) | 60 (42 new) | 63 (45 new) | 63 (45 new) |

## linear_cot
| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) | fails bifs only | fails worst only | fails both |
|---|---|---|---|---|---|---|---|---|---|
| own | 22 | 65 | 2 | 4.2 | -1.0 | 22 (100%) | 0 | 0 | 0 |
| 3B | 14 | 40 | 3 | 7.0 | -3.6 | 12 (86%) | 0 | 2 | 0 |
| 7B | 3 | 21 | 4 | 19.0 | -5.6 | 2 (67%) | 0 | 1 | 0 |
| 3B-proj | 17 | 10 | 3 | 29.2 | -3.1 | 15 (88%) | 0 | 2 | 0 |
| 7B-proj | 3 | 6 | 2 | 38.9 | -1.4 | 3 (100%) | 0 | 0 | 0 |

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
'<|im_end|>':16, ' Answer':5, '0':3, '.\n':2, 'First':2, ' $':2, '3':2, '9':2, ' an':2, ' from':1, 'ban':1, ' buys':1, ' So':1, ' distance':1, '7':1
