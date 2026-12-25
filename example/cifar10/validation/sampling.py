"""Reference order and augmentation RNG shared by the CIFAR audit tools."""

MASK64 = (1 << 64) - 1
GOLDEN_RATIO = 0x9E3779B97F4A7C15


def splitmix(state):
    while True:
        state = (state + GOLDEN_RATIO) & MASK64
        value = state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
        yield value ^ (value >> 31)


def epoch_order(count, seed, epoch):
    random = splitmix(seed + epoch * GOLDEN_RATIO)
    ids = list(range(count))
    for n in range(count, 1, -1):
        j = next(random) % n
        ids[n - 1], ids[j] = ids[j], ids[n - 1]
    return ids
