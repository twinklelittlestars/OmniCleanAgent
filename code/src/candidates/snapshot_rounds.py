from src.agent.scheduler import Route, key


def guarded_routes(results, engine=None, generation=0):
    routes = []
    for result in results:
        if result["status"] != "executed":
            continue
        columns = set(result["read_scope"]["columns"])
        read_versions = (
            {
                c: t.version
                for c, t in engine.tasks.items()
                if t.state == "committed" and c[1] in columns
            }
            if engine
            else {}
        )
        for p in result["proposals"]:
            target = (str(p["row_id"]), p["column"])
            refs = tuple(c for c in read_versions if c != target)

            def produce(
                observed, refs=refs, versions=read_versions, value=p["new_value"], engine=engine
            ):
                if engine and any(engine.tasks[c].version != versions[c] for c in refs):
                    return None
                return value

            routes.append(
                Route(
                    result["tool"],
                    target,
                    result["source_group"],
                    refs,
                    produce,
                    {
                        "input_snapshot": result["input_sha256"],
                        "generation": generation,
                        "immutable_training_snapshot": True,
                        "native_read_scope": result["read_scope"],
                    },
                )
            )
    return routes
