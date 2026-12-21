import re


def pattern_match(value, pattern, mode):
    fragment, position = pattern.rsplit("::", 1)
    position = int(position)
    if mode == "tokens":
        tokens = [x for x in re.split(r"(\d*\.\d+|\W)", str(value)) if x]
        return "".join(tokens[position:]).startswith(fragment)
    return str(value)[position : position + len(fragment)] == fragment
