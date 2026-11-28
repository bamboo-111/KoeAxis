"""verification/compare_exact: byte identity on authorized fixture references only."""
import hashlib
from host.contracts import effect


class Implementation:
    def __init__(self, settings):
        pass

    def invoke(self, operation, arguments, api):
        baseline, candidate = arguments["baseline"], arguments["candidate"]
        a = api.path(baseline, "read").read_bytes()
        b = api.path(candidate, "read").read_bytes()
        # Full byte mismatch positions, including length-only differences; no exemptions.
        differences = [i for i in range(max(len(a), len(b)))
                       if i >= len(a) or i >= len(b) or a[i] != b[i]]
        return {"diff": {"equal": a == b, "different_byte_offsets": differences,
                         "baseline_sha256": hashlib.sha256(a).hexdigest(),
                         "candidate_sha256": hashlib.sha256(b).hexdigest()}}, [
            effect(baseline, "read", "committed", "read exact fixture bytes"),
            effect(candidate, "read", "committed", "read exact fixture bytes")]
