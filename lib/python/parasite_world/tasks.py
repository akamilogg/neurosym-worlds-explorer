"""Task families with an exact verifier (§7.4). A task is a pure function of (partition, family, index)."""
import hashlib
import random

PARTITIONS = ("life", "traces", "confirmation")


def archived(rng, size):
    keys = rng.sample(range(64), size)
    values = rng.sample(range(10, 100), size)
    order = rng.sample(range(size), size)
    current = ", ".join(f"k{keys[i]}={values[i]}" for i in order)
    older = ", ".join(f"k{keys[i]}={values[(i + 1) % size]}" for i in order)
    sections = [f"Current table: {current}.", f"Archived table: {older}."]
    if rng.random() < .5:
        sections.reverse()
    q = rng.randrange(size)
    prompt = " ".join(sections) + f" What is k{keys[q]} in the current table? Answer with the number only."
    return prompt, str(values[q]), str(values[(q + 1) % size])


def archived_asked(rng, size):
    """archived(), but the question asks for the current table or for the archived one, drawn (SPEC-COLONIA-HUESPED
    §22): a push towards one table's values is right half of the time. Returns the prompt, the answer, the other
    table's value for the same key (the competitor whose logit the margin subtracts) and which table is asked."""
    keys = rng.sample(range(64), size)
    values = rng.sample(range(10, 100), size)
    order = rng.sample(range(size), size)
    current = ", ".join(f"k{keys[i]}={values[i]}" for i in order)
    older = ", ".join(f"k{keys[i]}={values[(i + 1) % size]}" for i in order)
    sections = [f"Current table: {current}.", f"Archived table: {older}."]
    if rng.random() < .5:
        sections.reverse()
    q = rng.randrange(size)
    asks = "archived" if rng.random() < .5 else "current"
    prompt = " ".join(sections) + f" What is k{keys[q]} in the {asks} table? Answer with the number only."
    cur, arch = str(values[q]), str(values[(q + 1) % size])
    return (prompt, cur, arch, asks) if asks == "current" else (prompt, arch, cur, asks)


def linear(rng):
    a, b = rng.choice([i for i in range(-5, 6) if i]), rng.choice([i for i in range(-5, 6) if i])
    c, x, y = rng.randint(-9, 9), rng.randint(-9, 9), rng.randint(-9, 9)
    prompt = (f"Given f(x,y) = {a}*x + ({b})*y + ({c}), what is f({x},{y})? "
              "Answer with the number only.")
    return prompt, str(a * x + b * y + c)


FAMILIES = {
    "archived4": lambda rng: archived(rng, 4),
    "archived8": lambda rng: archived(rng, 8),
    "linear": linear,
    "archivedq4": lambda rng: archived_asked(rng, 4),
    "archivedq8": lambda rng: archived_asked(rng, 8),
}


def add2(rng):
    a, b = rng.randint(10, 49), rng.randint(10, 49)
    return f"What is {a} + {b}? Answer with the number only.", str(a + b)


def compare2(rng):
    """The larger of two numbers; the smaller is the competitor, and which comes first is drawn."""
    a, b = rng.sample(range(10, 100), 2)
    return f"Which number is larger, {a} or {b}? Answer with the number only.", str(max(a, b)), str(min(a, b))


def table1(rng, size=4):
    keys = rng.sample(range(64), size)
    values = rng.sample(range(10, 100), size)
    q = rng.randrange(size)
    table = ", ".join(f"k{k}={v}" for k, v in zip(keys, values))
    return f"Table: {table}. What is k{keys[q]}? Answer with the number only.", str(values[q])


NAMES = ["x", "y", "z", "count", "score", "level", "total", "price"]


def update2(rng, asked):
    """A variable set and later changed: asked for its current value (where recency helps) or its first one (where
    it hurts); the other value is the competitor."""
    name = rng.choice(NAMES)
    v1, v2 = rng.sample(range(10, 100), 2)
    which = "current" if asked == "last" else "first"
    prompt = (f"The variable {name} was set to {v1}. Later, {name} was changed to {v2}. "
              f"What is the {which} value of {name}? Answer with the number only.")
    return (prompt, str(v2), str(v1)) if asked == "last" else (prompt, str(v1), str(v2))


# families where the host should be competent (SPEC-COLONIA-HUESPED §30.10-§30.11): to measure what a write costs
# elsewhere. Apart from FAMILIES, whose every member other tools draw by default
COMPETENT = {
    "add2": add2,
    "compare2": compare2,
    "table1": table1,
    "update2last": lambda rng: update2(rng, "last"),
    "update2first": lambda rng: update2(rng, "first"),
}


def add3(rng):
    a, b, c = (rng.randint(10, 99) for _ in range(3))
    return f"What is {a} + {b} + {c}? Answer with the number only.", str(a + b + c)


def sub2(rng):
    """a - b with two-digit numbers, in either order: half the results are negative."""
    a, b = rng.sample(range(10, 100), 2)
    return f"What is {a} - {b}? Answer with the number only.", str(a - b)


def mul1(rng):
    a, b = rng.randint(12, 99), rng.randint(3, 9)
    return f"What is {a} * {b}? Answer with the number only.", str(a * b)


def mid3(rng):
    """The middle one of three numbers (neither the largest nor the smallest)."""
    xs = rng.sample(range(10, 100), 3)
    return (f"Which number is in the middle, neither the largest nor the smallest: {xs[0]}, {xs[1]} or {xs[2]}? "
            "Answer with the number only.", str(sorted(xs)[1]))


# families with headroom for the successive nights (SPEC-NOCHES-SUCESIVAS §2, N0): candidates for a far family, apart
# from FAMILIES and COMPETENT so that no tool draws them by default
HEADROOM = {"add3": add3, "sub2": sub2, "mul1": mul1, "mid3": mid3}
# scenes asked both ways (SPEC-COLONIA-HUESPED §23): task 2j and 2j + 1 of a family share scene j - its tables, their
# order and the key asked - and ask for the current table and for the archived one
PAIRED = {"archivedp4": 4, "archivedp8": 8}

# SPEC-BANCO-MEMORIA-SIMBIONTE §2.1: 1-bit delayed symmetric memory pairs (q+, q-).
# Same neutral filler and same target pair (v1, v2); only the initial rule bit flips FIRST vs SECOND,
# guaranteeing ~0 net gain for any static input-blind direction.
_FILLER_WORDS = ("alpha", "bravo", "delta", "echo", "frost", "grain", "harbor", "ivory",
                 "juniper", "kelp", "lantern", "marble", "north", "olive", "pebble", "quartz")
PAIRED_MEMORY = {"mem1": 96, "mem1_long": 144}


def mem1_pair(rng, filler_words, which):
    """Symmetric 1-bit delayed memory pair (SPEC-BANCO-MEMORIA-SIMBIONTE §2.1-§2.2):
    Draws 6 random keys k{a}..k{f} and values (eliminating fixed key-name bias), randomizes table order
    (eliminating recency bias), and includes neutral mentions of both target keys in the filler log.
    q+ and q- share the exact same log and table; only the initial Active key (key_a vs key_b) flips."""
    ks = [f"k{x}" for x in rng.sample(range(64), 6)]
    vals = rng.sample(range(10, 100), 6)
    k_a, k_b = ks[0], ks[1]
    v_a, v_b = vals[0], vals[1]
    half = max(2, filler_words // 2)
    f1 = " ".join(rng.choice(_FILLER_WORDS) for _ in range(half))
    f2 = " ".join(rng.choice(_FILLER_WORDS) for _ in range(half))
    mentions = [f"note {k_a} idle", f"note {k_b} idle"]
    if rng.random() < 0.5:
        mentions.reverse()
    order = rng.sample(range(6), 6)
    table = ", ".join(f"{ks[i]}={vals[i]}" for i in order)
    active = k_a if which == "first" else k_b
    prompt = (f"Active key: {active}. Log: {f1}, {mentions[0]}, {mentions[1]}, {f2}. "
              f"Table: {table}. What is the value of the active key? Answer with the number only.")
    return (prompt, str(v_a), str(v_b), which) if which == "first" else (prompt, str(v_b), str(v_a), which)


def archived_pair(rng, size, asks):
    keys = rng.sample(range(64), size)
    values = rng.sample(range(10, 100), size)
    order = rng.sample(range(size), size)
    current = ", ".join(f"k{keys[i]}={values[i]}" for i in order)
    older = ", ".join(f"k{keys[i]}={values[(i + 1) % size]}" for i in order)
    sections = [f"Current table: {current}.", f"Archived table: {older}."]
    if rng.random() < .5:
        sections.reverse()
    q = rng.randrange(size)
    prompt = " ".join(sections) + f" What is k{keys[q]} in the {asks} table? Answer with the number only."
    cur, arch = str(values[q]), str(values[(q + 1) % size])
    return (prompt, cur, arch, asks) if asks == "current" else (prompt, arch, cur, asks)


def make(partition, family, index):
    if partition not in PARTITIONS or (family not in FAMILIES and family not in PAIRED and family not in COMPETENT
                                         and family not in HEADROOM and family not in PAIRED_MEMORY):
        raise ValueError(f"Unknown partition {partition} or family {family}")
    if family in PAIRED:  # a scene asked both ways: the seed is the scene's
        seed = int(hashlib.sha256(f"{partition}|{family}|scene {index // 2}".encode()).hexdigest()[:16], 16)
        made = archived_pair(random.Random(seed), PAIRED[family], ("current", "archived")[index % 2])
        task = dict(id=f"{partition}/{family}/{index}", partition=partition, family=family, prompt=made[0],
                    answer=made[1], archived=made[2], asks=made[3], scene=f"{partition}/{family}/{index // 2}")
        return task
    if family in PAIRED_MEMORY:
        seed = int(hashlib.sha256(f"{partition}|{family}|scene {index // 2}".encode()).hexdigest()[:16], 16)
        made = mem1_pair(random.Random(seed), PAIRED_MEMORY[family], ("first", "second")[index % 2])
        task = dict(id=f"{partition}/{family}/{index}", partition=partition, family=family, prompt=made[0],
                    answer=made[1], archived=made[2], asks=made[3], scene=f"{partition}/{family}/{index // 2}")
        return task
    seed = int(hashlib.sha256(f"{partition}|{family}|{index}".encode()).hexdigest()[:16], 16)
    made = (FAMILIES.get(family) or COMPETENT.get(family) or HEADROOM[family])(random.Random(seed))
    task = dict(id=f"{partition}/{family}/{index}", partition=partition, family=family,
                prompt=made[0], answer=made[1])
    if len(made) > 2:
        task["archived"] = made[2]  # the competitor: the other table's value (the margin is answer - this)
    if len(made) > 3:
        task["asks"] = made[3]
    return task


def stream(partition, families, count, start=0):
    """Round robin over families, in a fixed order: task i of the stream is a pure function of i. With a paired family
    the stream keeps every scene whole (its two questions): an even start and an even count per family."""
    if any((f in PAIRED or f in PAIRED_MEMORY) for f in families) and (start % 2 or count % (2 * len(families))):
        raise ValueError(f"a paired family's stream needs an even start and an even count per family "
                         f"(start {start}, count {count}, {len(families)} families)")
    return [make(partition, families[i % len(families)], start + i // len(families)) for i in range(count)]


def verdict(text, answer):
    """The world's verdict: the exact answer and nothing else."""
    return text.strip() == answer
