"""Reverse indices over version readers and constraint participants."""


def update(e, c, sources):
    for src in e.previous_reads.get(c, ()):
        e.readers[src].discard(c)
    for src in sources:
        e.readers[src].add(c)
    e.previous_reads[c] = sources


def locate(e, c, read):
    if read:
        return sorted(e.readers.get(c, ()), key=e.ordinal.get)
    return sorted(e.constraint_consumers.get(c, ()))
