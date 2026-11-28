"""module.registry (management): exact identity registration, STD-18 promotion, and STD-19 retirement."""
from host.contracts import ModuleError, artifact, clone, identity, ref, returned

MGMT_INTERFACE_VERSION = "0.2.0-mgmt"


def _mgmt_artifact(path, owner="module.registry"):
    value = artifact(path, owner=owner)
    value["writer_operation"] = ref("storage.artifacts", "write_fixture_json", MGMT_INTERFACE_VERSION)
    return value


class Implementation:
    def __init__(self, settings):
        self.records = {}
        self.retired = set()

    def invoke(self, operation, arguments, api):
        if operation == "register_implementation":
            record = arguments["record"]
            api.validate_record(record, allow_new=True)
            key = (record["implementation_id"], record["version"])
            if key in self.records:
                if self.records[key] != record:
                    raise ModuleError("BindingMismatch", "identity cannot be overwritten")
                return {"registered": identity(record)}, []
            path = _mgmt_artifact("registry/" + record["implementation_id"] + "-" + record["version"] + ".json")
            result = api.call(ref("storage.artifacts", "write_fixture_json", MGMT_INTERFACE_VERSION),
                              {"path": path, "payload": record}, [path])
            returned(result)
            api.register_record(record)
            self.records[key] = clone(record)
            return {"registered": identity(record)}, result["effects"]

        if operation == "query_binding":
            wanted = arguments["identity"]
            key = (wanted["implementation_id"], wanted["version"])
            record = self.records.get(key)
            if record is None or identity(record) != wanted:
                raise ModuleError("BindingMismatch", "exact registered identity not found")
            return {"record": clone(record)}, []

        if operation == "promote_implementation":
            source_id = arguments["source_identity"]
            target_record = arguments["target_record"]
            evidence = arguments["evidence"]
            src_key = (source_id["implementation_id"], source_id["version"])
            src_record = self.records.get(src_key)
            if src_record is None or identity(src_record) != source_id:
                raise ModuleError("AdmissionMismatch", "source implementation is not registered")
            if src_record["admission"] != "temporary" or src_key in self.retired:
                raise ModuleError("AdmissionMismatch", "source implementation must be an active temporary version")
            if target_record["admission"] != "official":
                raise ModuleError("AdmissionMismatch", "promoted target must have admission official")
            if target_record["module_id"] != src_record["module_id"]:
                raise ModuleError("AdmissionMismatch", "promoted target module_id mismatch")
            if not target_record["source"].startswith("modules/official/"):
                raise ModuleError("AdmissionMismatch", "official target source must reside under modules/official/")
            tgt_key = (target_record["implementation_id"], target_record["version"])
            if tgt_key in self.records:
                raise ModuleError("AdmissionMismatch", "promotion cannot overwrite an existing version")
            if (type(evidence) is not dict
                    or not isinstance(evidence.get("evidence_ref"), str) or not evidence["evidence_ref"]
                    or evidence.get("verified_digest") != target_record["content_digest"]
                    or evidence.get("blockers") != []
                    or evidence.get("behavior_coverage") != "complete"):
                raise ModuleError("AdmissionMismatch", "promotion evidence failed STD-18 gate")
            api.validate_record(target_record, allow_new=True)
            locator = "registry/promotion-" + target_record["implementation_id"] + "-" + target_record["version"] + ".json"
            audit_path = _mgmt_artifact(locator)
            audit_payload = {
                "source_identity": clone(source_id),
                "target_identity": identity(target_record),
                "evidence": clone(evidence),
            }
            result = api.call(ref("storage.artifacts", "write_fixture_json", MGMT_INTERFACE_VERSION),
                              {"path": audit_path, "payload": audit_payload}, [audit_path])
            returned(result)
            api.register_record(target_record)
            self.records[tgt_key] = clone(target_record)
            return {"promoted": identity(target_record), "audit_artifact": locator}, result["effects"]

        if operation == "retire_implementation":
            wanted = arguments["identity"]
            reason = arguments["reason"]
            key = (wanted["implementation_id"], wanted["version"])
            record = self.records.get(key)
            if record is None or identity(record) != wanted:
                raise ModuleError("BindingMismatch", "exact registered identity not found")
            if key in self.retired:
                raise ModuleError("AdmissionMismatch", "implementation is already retired")
            locator = "registry/retirement-" + wanted["implementation_id"] + "-" + wanted["version"] + ".json"
            audit_path = _mgmt_artifact(locator)
            audit_payload = {"retired_identity": clone(wanted), "reason": reason}
            result = api.call(ref("storage.artifacts", "write_fixture_json", MGMT_INTERFACE_VERSION),
                              {"path": audit_path, "payload": audit_payload}, [audit_path])
            returned(result)
            api.retire_record(wanted)
            self.retired.add(key)
            return {"retired": clone(wanted), "audit_artifact": locator}, result["effects"]

        raise ModuleError("UnknownOperation", "unsupported operation: " + str(operation))
