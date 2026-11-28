"""test.b00.worker: versioned controlled echo, partial-write and crash probes."""
from host.contracts import ModuleError, clone, ref, returned


class Implementation:
    def __init__(self, settings):
        self.label = settings["label"]

    def invoke(self, operation, arguments, api):
        if operation == "echo":
            return {"value": arguments["value"], "label": self.label, "context": clone(api.context)}, []
        if operation == "crash":
            raise ValueError("injected unexpected failure")
        path = arguments["path"]
        result = api.call(ref("storage.artifacts", "write_fixture_json"), arguments, [path])
        returned(result)
        raise ModuleError("InjectedFailure", "first write committed; second step deliberately failed",
                          partial={"first_written": True, "second_written": False},
                          effects=result["effects"], legacy_identity="B00.InjectedFailure",
                          causes=[{"identity": "B00.ControlledCause", "message": "fault injection after commit"}])
