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
}


def make(partition, family, index):
    if partition not in PARTITIONS or family not in FAMILIES:
        raise ValueError(f"Unknown partition {partition} or family {family}")
    seed = int(hashlib.sha256(f"{partition}|{family}|{index}".encode()).hexdigest()[:16], 16)
    made = FAMILIES[family](random.Random(seed))
    task = dict(id=f"{partition}/{family}/{index}", partition=partition, family=family,
                prompt=made[0], answer=made[1])
    if len(made) > 2:
        task["archived"] = made[2]
    return task


def stream(partition, families, count, start=0):
    """Round robin over families, in a fixed order: task i of the stream is a pure function of i."""
    return [make(partition, families[i % len(families)], start + i // len(families)) for i in range(count)]


def verdict(text, answer):
    """The world's verdict: the exact answer and nothing else."""
    return text.strip() == answer
