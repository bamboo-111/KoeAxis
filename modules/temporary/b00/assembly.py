"""assembly: query declared identities via host, then explicitly validate/install."""
from host.contracts import ref, returned


class Implementation:
    def __init__(self, settings):
        pass

    def invoke(self, operation, arguments, api):
        manifest = arguments["manifest"]
        records = []
        for wanted in manifest["implementations"]:
            records.append(returned(api.call(ref("module.registry", "query_binding"),
                                             {"identity": wanted}))["record"])
        if operation == "validate_manifest":
            binding = api.inspect_binding(manifest, records)
            return {"report": {"valid": True, "binding": binding}}, []
        return {"binding": api.install_binding(manifest, records)}, []
