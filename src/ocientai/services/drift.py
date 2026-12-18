"""Layer 9: schema drift watcher — diff catalogs, auto-update on change."""
from dataclasses import asdict


def diff_catalogs(old, new) -> dict:
    if old is None:
        return {"changed": True, "added_tables": [t.name for t in new.tables],
                "removed_tables": [], "added_columns": [], "removed_columns": [],
                "changed_columns": []}
    old_t = {t.name: t for t in old.tables}
    new_t = {t.name: t for t in new.tables}
    added_cols, removed_cols, changed_cols = [], [], []
    for name in old_t.keys() & new_t.keys():
        oc = {c.name: c for c in old_t[name].columns}
        nc = {c.name: c for c in new_t[name].columns}
        added_cols += [f"{name}.{c}" for c in nc.keys() - oc.keys()]
        removed_cols += [f"{name}.{c}" for c in oc.keys() - nc.keys()]
        for c in oc.keys() & nc.keys():
            if (oc[c].data_type or "") != (nc[c].data_type or "") or \
                    oc[c].distinct_count != nc[c].distinct_count:
                changed_cols.append(f"{name}.{c}")
    diff = {"added_tables": sorted(new_t.keys() - old_t.keys()),
            "removed_tables": sorted(old_t.keys() - new_t.keys()),
            "added_columns": sorted(added_cols),
            "removed_columns": sorted(removed_cols),
            "changed_columns": sorted(changed_cols)}
    diff["changed"] = any(diff.values())
    return diff


def check_drift(adapter, store, config, auto_update: bool = True) -> dict:
    """Re-fetch metadata; if drifted and auto_update, re-profile+glossary+metrics."""
    from ocientai.services import pipeline
    old = store.load_catalog()
    fresh = adapter.fetch_catalog()
    # carry profiling forward for diffing distinct counts
    if old:
        for table in fresh.tables:
            ot = old.table(table.name)
            if ot:
                for col in table.columns:
                    oc = ot.column(col.name)
                    if oc:
                        col.distinct_count = oc.distinct_count
    diff = diff_catalogs(old, fresh)
    result = {"drift": diff, "updated": False}
    if diff["changed"] and auto_update and config.ai_flag("drift_watcher", True):
        # granular first: column-level for changed columns, table-level for
        # added tables/columns; full Run All only when things were removed
        if diff["removed_tables"] or diff["removed_columns"] or old is None:
            summary = pipeline.run_all(adapter, store, config)
            result.update(updated=True, mode="full", summary=summary)
        else:
            refreshed = {"tables": [], "columns": []}
            tables = set(diff["added_tables"]) | {
                c.split(".")[0] for c in diff["added_columns"]}
            for name in sorted(tables):
                pipeline.refresh_table(adapter, store, config, name)
                refreshed["tables"].append(name)
            for qualified in diff["changed_columns"]:
                tname, cname = qualified.split(".", 1)
                if tname not in tables:
                    pipeline.refresh_column(adapter, store, config, tname, cname)
                    refreshed["columns"].append(qualified)
            result.update(updated=True, mode="granular", refreshed=refreshed)
        if config.automation_flag("auto_glossary_on_drift", True):
            terms = pipeline.run_glossary(store, adapter=adapter, config=config)
            result["glossary_refreshed"] = len(terms)
        store.log_run("drift", "updated", str({k: v for k, v in diff.items() if v})[:500])
    else:
        store.log_run("drift", "clean" if not diff["changed"] else "detected")
    return result
