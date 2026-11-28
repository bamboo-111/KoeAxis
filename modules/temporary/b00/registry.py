"""module.registry: temporary exact identity registration; no transitions/promotion."""
from host.contracts import ModuleError, artifact, clone, identity, ref, returned


class Implementation:
    def __init__(self, settings):
        self.records = {}

    def invoke(self, operation, arguments, api):
        if operation == "register_implementation":
            record = arguments["record"]
            api.validate_record(record)
            key = (record["implementation_id"], record["version"])
            if key in self.records:
                if self.records[key] != record:
                    raise ModuleError("BindingMismatch", "identity cannot be overwritten")
                return {"registered": identity(record)}, []
            path = artifact("registry/" + record["implementation_id"] + "-" + record["version"] + ".json", "module.registry")
            result = api.call(ref("storage.artifacts", "write_fixture_json"),
                              {"path": path, "payload": record}, [path])
            returned(result)
            self.records[key] = clone(record)  # publish only after explicit persistence succeeds
            return {"registered": identity(record)}, result["effects"]
        wanted = arguments["identity"]
        record = self.records.get((wanted["implementation_id"], wanted["version"]))
        if record is None or identity(record) != wanted:
            raise ModuleError("BindingMismatch", "exact registered identity not found")
        return {"record": clone(record)}, []
