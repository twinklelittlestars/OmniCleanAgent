"""Pure execution/serialization accelerators; no decisions or evidence are changed."""
from functools import lru_cache
import gzip
import json
import sys


def install_cell_key_cache():
    """Memoize the frozen pure key(cell) function, retaining its exact spelling.

    Replacement is restricted to loaded relclean modules holding the identical
    original function. No task/candidate/version state enters this cache.
    """
    import autonomous

    original = autonomous.key

    @lru_cache(maxsize=65536)
    def cached_tuple(cell):
        return original(cell)

    def cached(cell):
        return cached_tuple(tuple(cell))

    patched = []
    for name, module in list(sys.modules.items()):
        if getattr(module, "key", None) is original:
            module.key = cached
            patched.append(name)
    cached.cache_info = cached_tuple.cache_info
    return {"patched_modules": sorted(patched), "function": cached}


def dump_graph_gzip(artifact, path, chunk_characters=1024 * 1024):
    """Preserve exact default JSON text using C-encoded audit records.

    Split only the root mapping and its immediate list/dict values. Each record
    is encoded by the standard C encoder, then buffered to roughly one MiB. This
    removes millions of Python encoder tokens/writes without dropping any audit
    information. Peak extra buffering is one chunk plus the largest audit record.
    """
    encoder = json.JSONEncoder(default=str)

    def sections():
        if not isinstance(artifact, dict) or not all(isinstance(k, str) for k in artifact):
            yield encoder.encode(artifact)
            return
        yield "{"
        for index, (key, value) in enumerate(artifact.items()):
            if index:
                yield ", "
            yield encoder.encode(key)
            yield ": "
            if isinstance(value, list):
                yield "["
                for i, item in enumerate(value):
                    if i:
                        yield ", "
                    yield encoder.encode(item)
                yield "]"
            elif isinstance(value, dict) and all(isinstance(k, str) for k in value):
                yield "{"
                for i, (name, item) in enumerate(value.items()):
                    if i:
                        yield ", "
                    yield encoder.encode(name)
                    yield ": "
                    yield encoder.encode(item)
                yield "}"
            else:
                yield encoder.encode(value)
        yield "}"

    with gzip.open(path, "wt") as stream:
        pieces, size = [], 0
        for piece in sections():
            pieces.append(piece)
            size += len(piece)
            if size >= chunk_characters:
                stream.write("".join(pieces))
                pieces.clear()
                size = 0
        if pieces:
            stream.write("".join(pieces))
