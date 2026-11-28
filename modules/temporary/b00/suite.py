"""test.b00/run owns explicit verification order. All integrations use the host API."""
from host.contracts import ModuleError, artifact, clone, identity, json_bytes, ref, returned


class Implementation:
    def __init__(self, settings):
        pass

    def invoke(self, operation, arguments, api):
        checks, effects = [], []

        def check(name, condition, observed=None):
            checks.append({"id": name, "passed": bool(condition), "observed": clone(observed)})
            if not condition:
                raise ModuleError("VerificationFailed", name, partial={"checks": checks}, effects=effects)

        def call(module, op, args, artifacts=None):
            result = api.call(ref(module, op), args, artifacts)
            effects.extend(result["effects"])
            return result

        def root(task, module, op, args, artifacts=None, version="0.1.0-b00", overrides=None):
            result = api.invoke_root(task, ref(module, op, version), args, artifacts, overrides)
            effects.extend(result["effects"])
            return result

        def rejected(name, result, code):
            check(name, result["outcome"] == "host_rejected" and
                  result["host_rejected"]["code"] == code and not result["host_rejected"]["execution_started"], result)

        def raised(name, result, category):
            check(name, result["outcome"] == "raised" and result["raised"]["category"] == category, result)

        def write(path, payload):
            resource = artifact(path)
            receipt = returned(call("storage.artifacts", "write_fixture_json",
                                    {"path": resource, "payload": payload}, [resource]))["result"]
            resource["content_identity"] = receipt["sha256"]
            return resource

        def compare(a, b):
            return returned(call("verification", "compare_exact", {"baseline": a, "candidate": b, "exemptions": []}, [a, b]))["diff"]

        def started(snapshot, module=None, op=None):
            return [e for e in snapshot["trace"] if e["event"] == "started" and
                    (module is None or e["request"]["target"]["module_id"] == module) and
                    (op is None or e["request"]["target"]["operation_id"] == op)]

        records = api.catalog_snapshot()
        for record in records:
            registered = returned(call("module.registry", "register_implementation", {"record": record}))["registered"]
            check("register-" + record["implementation_id"], registered == identity(record), registered)
        worker1 = next(r for r in records if r["implementation_id"] == "b00-worker-v1")
        worker2 = next(r for r in records if r["implementation_id"] == "b00-worker-v2")
        driver = next(r for r in records if r["module_id"] == "test.b00.driver")
        storage = next(r for r in records if r["module_id"] == "storage.artifacts")
        verification = next(r for r in records if r["module_id"] == "verification")
        # Idempotent registration is a module decision, not a host retry.
        before = len(started(api.snapshot(), "storage.artifacts"))
        returned(call("module.registry", "register_implementation", {"record": worker1}))
        check("registration-idempotent-no-second-write", len(started(api.snapshot(), "storage.artifacts")) == before)
        tampered = clone(worker1)
        tampered["content_digest"] = "0" * 64
        raised("register-reject-digest", call("module.registry", "register_implementation", {"record": tampered}), "BindingMismatch")
        official = clone(worker1)
        official["admission"] = "official"
        rejected("no-promotion", call("module.registry", "register_implementation", {"record": official}), "INVALID_ENVELOPE")
        missing = identity(worker1)
        missing["implementation_id"] = "not-registered"
        raised("query-exact-missing", call("module.registry", "query_binding", {"identity": missing}), "BindingMismatch")
        latest = identity(worker1)
        latest["version"] = "latest"
        rejected("no-latest-resolution", call("module.registry", "query_binding", {"identity": latest}), "INVALID_ENVELOPE")
        queried = returned(call("module.registry", "query_binding", {"identity": identity(worker1)}))["record"]
        queried["settings"]["label"] = "mutated"
        check("registry-return-is-copy", returned(call("module.registry", "query_binding", {"identity": identity(worker1)}))["record"] == worker1)

        root_ops = [ref("test.b00.driver", x) for x in ("relay", "relay_failure", "probe_undeclared")]
        root_ops += [ref("test.b00.worker", x) for x in ("echo", "fail_after_write", "crash")]
        root_ops += [ref("storage.artifacts", "write_fixture_json")]
        manifest1 = {"binding_id": "fixture-v1", "implementations": [identity(r) for r in (storage, verification, driver, worker1)],
                     "root_operations": root_ops}
        incomplete = {"binding_id": "incomplete", "implementations": [identity(driver)], "root_operations": [ref("test.b00.driver", "relay")]}
        raised("missing-dependency", call("assembly", "validate_manifest", {"manifest": incomplete}), "BindingMismatch")
        wrong_version = clone(manifest1)
        wrong_version["root_operations"][0]["interface_version"] = "0.1.0-draft"
        raised("assembly-exact-interface", call("assembly", "validate_manifest", {"manifest": wrong_version}), "BindingMismatch")
        returned(call("assembly", "validate_manifest", {"manifest": manifest1}))
        before_fixture = len(started(api.snapshot(), "test.b00.worker"))
        loaded = returned(call("assembly", "load_combination", {"manifest": manifest1}))["binding"]
        check("assembly-does-not-run-dependencies", len(started(api.snapshot(), "test.b00.worker")) == before_fixture)
        raised("binding-id-cannot-overwrite", call("assembly", "load_combination", {"manifest": manifest1}), "BindingMismatch")
        loaded["implementations"][-1]["content_digest"] = "0" * 64
        manifest1["root_operations"].clear()
        task1 = api.new_task("task-v1", "fixture-v1")
        first = returned(root(task1, "test.b00.driver", "relay", {"value": "fixed"}))
        check("binding-input-and-output-isolation", first["child"]["label"] == "v1", first)
        check("context-inherited", first["child"]["context"]["parent_call_id"] == first["context"]["call_id"] and
              all(first["child"]["context"][k] == first["context"][k] for k in ("run_id", "binding_id", "trace_ref", "resource_scope_id")), first)
        roots2 = [ref("test.b00.driver", x) for x in ("relay", "relay_failure", "probe_undeclared")]
        roots2 += [ref("test.b00.worker", x) for x in ("echo", "fail_after_write", "crash")]
        roots2 += [ref("storage.artifacts", "write_fixture_json")]
        manifest2 = {"binding_id": "fixture-v2", "implementations": [identity(r) for r in (storage, verification, driver, worker2)], "root_operations": roots2}
        returned(call("assembly", "load_combination", {"manifest": manifest2}))
        task2 = api.new_task("task-v2", "fixture-v2")
        new = returned(root(task2, "test.b00.driver", "relay", {"value": "fixed"}))
        old = returned(root(task1, "test.b00.driver", "relay", {"value": "fixed"}))
        check("old-task-and-child-remain-v1", new["child"]["label"] == "v2" and old["child"]["label"] == "v1", {"old": old, "new": new})
        try:
            api.new_task("task-v1", "fixture-v2")
        except ModuleError as exc:
            check("existing-task-rebind-rejected", exc.error["category"] == "BindingMismatch", exc.error)
        else:
            check("existing-task-rebind-rejected", False)
        spoof = {"run_id": "task-v1", "binding_id": "fixture-v2"}
        rejected("forged-task-binding", root(spoof, "test.b00.worker", "echo", {"value": 0}), "BINDING_MISMATCH")
        rejected("unknown-module", root(task1, "unknown", "echo", {"value": 0}), "UNKNOWN_MODULE")
        rejected("unknown-operation", root(task1, "test.b00.worker", "missing", {}), "UNKNOWN_OPERATION")
        rejected("version-mismatch", root(task1, "test.b00.worker", "echo", {"value": 0}, version="0.1.0-draft"), "VERSION_MISMATCH")
        rejected("root-permission", root(task1, "verification", "compare_exact", {}), "CAPABILITY_DENIED")
        count = len(started(api.snapshot(), "test.b00.worker"))
        probe = returned(root(task1, "test.b00.driver", "probe_undeclared", {}))["rejection"]
        rejected("undeclared-call", probe, "UNDECLARED_DEPENDENCY")
        check("undeclared-target-not-executed", len(started(api.snapshot(), "test.b00.worker")) == count)
        rejected("missing-input", root(task1, "test.b00.worker", "echo", {}), "INVALID_ENVELOPE")
        rejected("extra-input", root(task1, "test.b00.worker", "echo", {"value": 0, "hidden": True}), "INVALID_ENVELOPE")
        rejected("nonfinite-input", root(task1, "test.b00.worker", "echo", {"value": float("nan")}), "INVALID_ENVELOPE")
        rejected("callable-input", root(task1, "test.b00.worker", "echo", {"value": lambda: None}), "INVALID_ENVELOPE")
        rejected("nonempty-config", root(task1, "test.b00.worker", "echo", {"value": 0}, overrides={"config_view": {"entries": {"x": 1}, "provenance": [], "evaluation_records": []}}), "INVALID_ENVELOPE")
        rejected("unsupported-resource", root(task1, "test.b00.worker", "echo", {"value": 0}, overrides={"resource_handles": [{}]}), "INVALID_ENVELOPE")
        for i, value in enumerate([None, False, 0, "", [], {}]):
            response = returned(root(task1, "test.b00.worker", "echo", {"value": value}))
            check("presence-" + str(i), json_bytes(response["value"]) == json_bytes(value), response["value"])

        denied = artifact("fixtures/denied.json")
        rejected("missing-artifact-grant", root(task1, "storage.artifacts", "write_fixture_json", {"path": denied, "payload": {}}), "CAPABILITY_DENIED")
        rejected("relay-missing-artifact-grant", root(task1, "test.b00.driver", "relay_failure", {"path": denied, "payload": {}}), "CAPABILITY_DENIED")
        rejected("worker-missing-artifact-grant", root(task1, "test.b00.worker", "fail_after_write", {"path": denied, "payload": {}}), "CAPABILITY_DENIED")
        for index, locator in enumerate(["../escape.json", "/outside.json", "C:/outside.json", "fixtures/CON.json"]):
            unsafe = artifact("unsafe.json")
            unsafe["locator"] = locator
            rejected("path-denied-" + str(index), root(task1, "storage.artifacts", "write_fixture_json", {"path": unsafe, "payload": {}}, [unsafe]), "CAPABILITY_DENIED")
        read_only = artifact("fixtures/read-only.json")
        read_only["permissions"] = ["read"]
        rejected("read-only-write-denied", root(task1, "storage.artifacts", "write_fixture_json", {"path": read_only, "payload": {}}, [read_only]), "CAPABILITY_DENIED")
        partial = artifact("fixtures/partial.json")
        failure = root(task1, "test.b00.driver", "relay_failure", {"path": partial, "payload": {"first": "committed"}}, [partial])
        raised("nested-error-propagation", failure, "InjectedFailure")
        check("partial-side-effect-preserved", failure["raised"]["partial_result"] == {"first_written": True, "second_written": False} and
              failure["effects"][0]["commit_state"] == "committed" and failure["raised"]["legacy_identity"] == "B00.InjectedFailure" and
              failure["raised"]["cause_chain"][0]["identity"] == "B00.ControlledCause", failure)
        gold = write("fixtures/expected.json", {"first": "committed"})
        check("committed-file-not-rolled-back", compare(gold, partial)["equal"])
        different = write("fixtures/different.json", {"first": "committed "})
        difference = compare(gold, different)
        check("exact-diff-no-whitespace-exemption", not difference["equal"] and bool(difference["different_byte_offsets"]), difference)
        rejected("no-dynamic-exemptions", call("verification", "compare_exact", {"baseline": gold, "candidate": partial, "exemptions": ["whitespace"]}, [gold, partial]), "INVALID_ENVELOPE")
        stale = clone(gold)
        stale["content_identity"] = "0" * 64
        rejected("stale-artifact-identity", call("verification", "compare_exact", {"baseline": stale, "candidate": partial, "exemptions": []}, [stale, partial]), "CAPABILITY_DENIED")
        rejected("no-fixture-overwrite", root(task1, "storage.artifacts", "write_fixture_json", {"path": partial, "payload": {}}, [partial]), "CAPABILITY_DENIED")
        unexpected = root(task1, "test.b00.worker", "crash", {})
        raised("unexpected-error-is-not-success", unexpected, "UnexpectedModuleError")
        check("unexpected-effects-are-unknown", unexpected["effects"][0]["commit_state"] == "unknown", unexpected)
        integrity = returned(call("test.b00.integrity", "run", {}))
        checks.extend(integrity["checks"])
        snap = api.snapshot()
        check("no-host-retry", len(started(snap, "test.b00.worker", "fail_after_write")) == 1 and len(started(snap, "test.b00.worker", "crash")) == 1)
        child_errors = [e["result"]["raised"] for e in snap["trace"] if e["event"] == "finished" and e["result"].get("outcome") == "raised" and e["result"]["raised"]["category"] == "InjectedFailure"]
        check("error-fields-unchanged-across-two-levels", len(child_errors) == 2 and child_errors[0] == child_errors[1], child_errors)
        # Consistency of the actual runtime trace and frozen binding closure.
        check("all-bindings-temporary", all(b["combination_status"] == "temporary" for b in snap["bindings"].values()))
        check("no-legacy-or-model-targets", all(e["request"]["target"]["module_id"] in {r["module_id"] for r in records} for e in started(snap)))
        report = {"plan_id": arguments["plan_id"], "status": "passed", "checks": checks,
                  "passed": len(checks), "failed": 0, "implementations": [identity(r) for r in records],
                  "environment": snap["environment"], "snapshot_boundary": "before evidence writes; outer test call still active", "unverified": integrity["unverified"],
                  "P1_passed": False, "P2_passed": False, "B00_full_passed": False,
                  "promotions": 0, "legacy_business_executed": False, "models_run": False}
        write("evidence/snapshot.json", snap)
        write("evidence/report.json", report)
        return {"report": report}, effects
