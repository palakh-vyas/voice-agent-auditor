from src.schema import Call, Turn


def mk(lines, call_id="t1"):
    """mk(["A: hello", "C: hi"]) -> Call. 'A:' = agent, 'C:' = customer."""
    turns = tuple(Turn("agent" if l.startswith("A:") else "customer", l[2:].strip()) for l in lines)
    return Call(call_id, turns)
