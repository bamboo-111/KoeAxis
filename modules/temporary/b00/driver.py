"""test.b00.driver: declared relay and deliberately undeclared-call probe."""
from host.contracts import clone, ref, returned


class Implementation:
    def __init__(self, settings):
        pass

    def invoke(self, operation, arguments, api):
        if operation == "relay_failure":
            result = api.call(ref("test.b00.worker", "fail_after_write"), arguments, [arguments["path"]])
            return returned(result), result["effects"]
        if operation == "probe_undeclared":
            result = api.call(ref("test.b00.worker", "echo"), {"value": "must-not-run"})
            return {"rejection": result}, []
        result = api.call(ref("test.b00.worker", "echo"), arguments)
        return {"child": returned(result), "context": clone(api.context)}, result["effects"]
