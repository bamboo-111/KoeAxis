"""assembly (management): manifest validation, task-boundary combination switching, and safe unloading."""
from host.contracts import ModuleError, clone, ref, returned

MGMT_INTERFACE_VERSION = "0.2.0-mgmt"


class Implementation:
    def __init__(self, settings):
        self.active_binding_id = None
        self.activation_history = []

    def invoke(self, operation, arguments, api):
        if operation in ("validate_manifest", "load_combination"):
            manifest = arguments["manifest"]
            records = []
            for wanted in manifest["implementations"]:
                records.append(returned(api.call(ref("module.registry", "query_binding", MGMT_INTERFACE_VERSION),
                                                 {"identity": wanted}))["record"])
            if operation == "validate_manifest":
                binding = api.inspect_binding(manifest, records)
                return {"report": {"valid": True, "binding": binding}}, []
            return {"binding": api.install_binding(manifest, records)}, []

        if operation == "activate_combination":
            binding_id = arguments["binding_id"]
            status = api.binding_status(binding_id)
            if not status["installed"] or status["unloaded"]:
                raise ModuleError("BindingMismatch", "cannot activate uninstalled binding: " + binding_id)
            self.active_binding_id = binding_id
            self.activation_history.append({"sequence": len(self.activation_history) + 1, "binding_id": binding_id})
            return {"active_binding_id": binding_id, "history": clone(self.activation_history)}, []

        if operation == "query_active":
            return {"active_binding_id": self.active_binding_id, "history": clone(self.activation_history)}, []

        if operation == "unload_combination":
            binding_id = arguments["binding_id"]
            if binding_id == self.active_binding_id:
                raise ModuleError("PermissionDenied", "cannot unload currently active binding")
            unloaded = api.unload_binding(binding_id)
            return {"unloaded": unloaded["unloaded"], "binding_id": binding_id}, []

        raise ModuleError("UnknownOperation", "unsupported operation: " + str(operation))
