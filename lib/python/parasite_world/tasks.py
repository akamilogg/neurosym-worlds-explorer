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
# scenes asked both ways (SPEC-COLONIA-HUESPED §23): task 2j and 2j + 1 of a family share scene j - its tables, their
# order and the key asked - and ask for the current table and for the archived one
PAIRED = {"archivedp4": 4, "archivedp8": 8}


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
    if partition not in PARTITIONS or (family not in FAMILIES and family not in PAIRED):
        raise ValueError(f"Unknown partition {partition} or family {family}")
    if family in PAIRED:  # a scene asked both ways: the seed is the scene's
        seed = int(hashlib.sha256(f"{partition}|{family}|scene {index // 2}".encode()).hexdigest()[:16], 16)
        made = archived_pair(random.Random(seed), PAIRED[family], ("current", "archived")[index % 2])
        task = dict(id=f"{partition}/{family}/{index}", partition=partition, family=family, prompt=made[0],
                    answer=made[1], archived=made[2], asks=made[3], scene=f"{partition}/{family}/{index // 2}")
        return task
    seed = int(hashlib.sha256(f"{partition}|{family}|{index}".encode()).hexdigest()[:16], 16)
    made = FAMILIES[family](random.Random(seed))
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
    if any(f in PAIRED for f in families) and (start % 2 or count % (2 * len(families))):
        raise ValueError(f"a paired family's stream needs an even start and an even count per family "
                         f"(start {start}, count {count}, {len(families)} families)")
    return [make(partition, families[i % len(families)], start + i // len(families)) for i in range(count)]


def verdict(text, answer):
    """The world's verdict: the exact answer and nothing else."""
    return text.strip() == answer
