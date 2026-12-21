from functools import lru_cache
import gzip
import json
import sys


def install_cell_key_cache():
    from src.agent import scheduler as autonomous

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
