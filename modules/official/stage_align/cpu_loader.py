"""CPU model loading, BF16 storage streaming, and resource validation for official `stage.align`."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

from host.contracts import ModuleError
from modules.official.common import model_runtime, vendor_qwen

LOGGER = logging.getLogger(__name__)

_STREAM_CHECKPOINT_SHA = "47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7"
_STREAM_CONFIG_SHA = "d616c65d46c4b90bdc651b0a0963ea932732241140f337f9bb6b0335a9c8ef09"
_STREAM_PARAMETER_COUNT = 708
_GATHER_EMBEDDING_SHAPE = (152064, 1024)
_STREAM_BUFFERS = {
    "thinker.audio_tower.positional_embedding.positional_embedding": (
        "073cb4d5ea3171abc96e9111ee28afb75f461a7b04f2d3ceef28ded059c8ecc7",
        "6bd3feb3adfbc3f238b71fcc1d212c2a89836b2b3fc09743e7467b5daec0da86",
    ),
    "thinker.model.rotary_emb.inv_freq": (
        "138c99b109d7affbfba059e435670918fe4531bce4709b6e86f3f22f7ef80f6e",
    ),
}
_STREAM_BUFFER_SHAPES = {
    "thinker.audio_tower.positional_embedding.positional_embedding": (1500, 1024),
    "thinker.model.rotary_emb.inv_freq": (64,),
}
_STREAM_BUFFER_MAX_ABS_TOL = 1e-5


def resource_device(resources=None) -> str:
    """Validate and extract align_resources.device."""
    device = resources.get("device", "cuda") if isinstance(resources, dict) else "cuda"
    if type(device) is not str or device not in ("cpu", "cuda"):
        raise ModuleError("InvalidConfig", "align_resources.device must be cpu or cuda")
    return device


def model_options(device: str) -> dict[str, str]:
    return {"device": device, "dtype": "float32" if device == "cpu" else "fp16"}


def validate_align_resources(resources: dict | None) -> dict:
    """Validate explicit read-only alignment resources."""
    device = resource_device(resources)
    names = {
        "cache": True,
        "asr_model": True,
        "align_model": True,
        "mfa_exe": False,
        "mfa_dictionary": False,
        "mfa_acoustic": False,
    }
    required = set(names) - (
        {"asr_model"}
        if isinstance(resources, dict) and resources.get("short_window_asr") is False
        else set()
    )
    if (
        not isinstance(resources, dict)
        or not required <= set(resources)
        or set(resources) - set(names) - {"short_window_asr", "on_content_mismatch", "device"}
    ):
        raise ValueError("all explicit alignment resources are required")
    if type(resources.get("short_window_asr", True)) is not bool:
        raise ValueError("short_window_asr must be boolean")
    if resources.get("on_content_mismatch", "fail") not in ("fail", "keep_initial"):
        raise ValueError("invalid on_content_mismatch")
    resolved = {
        "device": device,
        "short_window_asr": resources.get("short_window_asr", True),
        "on_content_mismatch": resources.get("on_content_mismatch", "fail"),
    }
    for key, directory in names.items():
        if key not in resources:
            continue
        value = resources[key]
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("alignment resource must be absolute: " + key)
        path = Path(value).resolve()
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError("alignment resource missing: " + key)
        resolved[key] = path
    return resolved


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_sha256_cached(path: Path, cache_dir: Path | str | None = None) -> str:
    """Return SHA256 using stat-verified (dev, ino, size, mtime_ns) sidecar cache to avoid re-hashing 1.75GB weights."""
    resolved = Path(path).resolve()
    st = resolved.stat()
    stat_sig = [int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns)]
    cache_name = f".koeaxis_sha256_{hashlib.sha256(str(resolved).encode('utf-8')).hexdigest()[:16]}.json"
    candidates = [resolved.with_name(resolved.name + ".koeaxis.sha256.json")]
    extra_dir = cache_dir or os.environ.get("KOEAXIS_SHA256_CACHE_DIR") or ""
    if extra_dir:
        candidates.append(Path(extra_dir) / cache_name)
    candidates.append(Path(tempfile.gettempdir()) / cache_name)
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            cached = json.loads(cand.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("stat") == stat_sig
                and isinstance(cached.get("sha256"), str)
                and len(cached["sha256"]) == 64
            ):
                return str(cached["sha256"])
        except (OSError, ValueError):
            continue
    digest = _file_sha256(resolved)
    payload = json.dumps({"stat": stat_sig, "sha256": digest}, ensure_ascii=True) + "\n"
    for cand in candidates:
        try:
            cand.parent.mkdir(parents=True, exist_ok=True)
            tmp = cand.with_name(cand.name + f".{os.getpid()}.tmp")
            tmp.write_text(payload, encoding="utf-8", newline="\n")
            os.replace(tmp, cand)
            break
        except OSError:
            continue
    return digest


def _stream_storage_eligible(model, bf16_storage: str | None = None) -> bool:
    """Only enable for the exact checkpoint and config measured for equivalence."""
    setting = os.environ.get("KOEAXIS_ALIGN_BF16_STORAGE", "1") if bf16_storage is None else bf16_storage
    if setting not in ("0", "1", "2", "3"):
        raise ModuleError("InvalidConfig", "KOEAXIS_ALIGN_BF16_STORAGE must be 0, 1, 2 or 3")
    if setting == "0":
        return False
    path = Path(model.model_name)
    cache_dir = getattr(model, "model_cache_dir", None)
    try:
        return (
            _file_sha256_cached(path / "config.json", cache_dir=cache_dir) == _STREAM_CONFIG_SHA
            and _file_sha256_cached(path / "model.safetensors", cache_dir=cache_dir) == _STREAM_CHECKPOINT_SHA
        )
    except OSError:
        return False


def _validate_stream_buffer(name: str, value, torch) -> bool:
    """Validate float32 non-checkpoint buffers across OS/ISA libm 1-ULP variations."""
    expected_hashes = _STREAM_BUFFERS.get(name)
    expected_shape = _STREAM_BUFFER_SHAPES.get(name)
    if expected_hashes is None or expected_shape is None:
        return False
    if value.dtype != torch.float32 or tuple(value.shape) != expected_shape:
        return False
    arr = value.detach().cpu().contiguous().numpy()
    if hashlib.sha256(arr.tobytes()).hexdigest() in expected_hashes:
        return True
    import numpy as np

    if not np.all(np.isfinite(arr)):
        return False
    if name == "thinker.audio_tower.positional_embedding.positional_embedding":
        length, channels = expected_shape
        half = channels // 2
        log_inc = np.log(10000.0) / (half - 1)
        inv_ts = np.exp(-log_inc * np.arange(half, dtype=np.float64))
        scaled = np.arange(length, dtype=np.float64)[:, None] * inv_ts[None, :]
        ref = np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)
        return float(np.max(np.abs(arr - ref))) <= _STREAM_BUFFER_MAX_ABS_TOL
    if name == "thinker.model.rotary_emb.inv_freq":
        head_dim = expected_shape[0] * 2
        ref = (1.0 / (1000000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))).astype(np.float32)
        return float(np.max(np.abs(arr - ref))) <= _STREAM_BUFFER_MAX_ABS_TOL
    return False


def _trim_linux_heap() -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _stream_float32_parameters(model, torch) -> None:
    """Keep checkpoint-exact BF16 storage; materialize FP32 for each access."""
    from torch import nn
    from torch.nn.utils import parametrize
    from transformers import PreTrainedModel

    seen_buffers: set[str] = set()
    for name, value in model.named_buffers():
        if value.is_floating_point():
            if value.dtype != torch.float32:
                raise ModuleError("InvalidModel", "unexpected floating buffer dtype")
            if not _validate_stream_buffer(name, value, torch):
                raise ModuleError("InvalidModel", "float32 alignment buffers differ from validated baseline")
            seen_buffers.add(name)
    if seen_buffers != set(_STREAM_BUFFERS):
        raise ModuleError("InvalidModel", "float32 alignment buffers differ from validated baseline")

    class Float32Parameter(nn.Module):
        def forward(self, source):
            return source.to(dtype=torch.float32)

    overrides = {}
    count = 0
    for module in list(model.modules()):
        if isinstance(module, PreTrainedModel):
            cls = type(module)
            if cls not in overrides:
                overrides[cls] = type(
                    "_Float32Compute" + cls.__name__,
                    (cls,),
                    {"dtype": property(lambda self: torch.float32)},
                )
            module.__class__ = overrides[cls]
        for name, parameter in list(module.named_parameters(recurse=False)):
            if parameter.dtype == torch.bfloat16:
                parametrize.register_parametrization(module, name, Float32Parameter(), unsafe=True)
                count += 1
            elif parameter.is_floating_point() and parameter.dtype != torch.float32:
                raise ModuleError("InvalidModel", "unexpected alignment parameter dtype")
    if count != _STREAM_PARAMETER_COUNT:
        raise ModuleError("InvalidModel", "alignment parameter layout differs from validated baseline")


def _gather_bf16_embedding(model, torch) -> bool:
    """Select exact BF16 rows before widening; leave direct weight access unchanged."""
    from types import MethodType
    from torch.nn import functional as F
    from torch.nn.utils import parametrize

    try:
        embedding = model.get_submodule("thinker.model.embed_tokens")
        weight = embedding.parametrizations.weight.original
    except (AttributeError, KeyError):
        return False
    if (
        not isinstance(embedding, torch.nn.Embedding)
        or not parametrize.is_parametrized(embedding, "weight")
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != _GATHER_EMBEDDING_SHAPE
        or embedding.max_norm is not None
        or embedding.scale_grad_by_freq
        or embedding.sparse
    ):
        return False
    original = embedding.forward

    def forward(self, indices):
        if not torch.is_inference_mode_enabled():
            return original(indices)
        rows = F.embedding(
            indices,
            self.parametrizations.weight.original,
            self.padding_idx,
            None,
            self.norm_type,
            False,
            False,
        )
        return rows.to(dtype=torch.float32)

    embedding.forward = MethodType(forward, embedding)
    return True


class _StreamCheckpoint:
    """Keep a read-only file identity for the lifetime of streamed weights."""

    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint)
        self.fd = None
        self.handle = None
        self.kernel = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateFileW.argtypes = (
                wintypes.LPCWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.HANDLE,
            )
            self.kernel.CreateFileW.restype = wintypes.HANDLE
            self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            handle = self.kernel.CreateFileW(str(self.checkpoint), 0x80000000, 0x1, None, 3, 0x80, None)
            if handle == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_last_error(), "cannot lock streaming checkpoint read-only")
            self.handle = handle
            self.read_path = self.checkpoint
        elif sys.platform.startswith("linux"):
            self.fd = os.open(self.checkpoint, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            self.read_path = Path("/proc/self/fd") / str(self.fd)
            if not self.read_path.exists():
                raise OSError("streaming requires /proc/self/fd")
        else:
            raise OSError("streaming checkpoint lease unsupported on this platform")

    def signature(self):
        def values(info):
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

        current = values(os.stat(self.checkpoint))
        if self.fd is not None and values(os.fstat(self.fd)) != current:
            raise OSError("streaming checkpoint path changed")
        return current

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.handle is not None:
            self.kernel.CloseHandle(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


def _stream_mapped_parameters(model, checkpoint, torch) -> bool:
    """Opt-in inference-only per-access safetensors views for the validated checkpoint."""
    from types import MethodType
    from safetensors import safe_open
    from torch.nn.utils import parametrize
    from transformers import PreTrainedModel

    try:
        lease = _StreamCheckpoint(checkpoint)
        expected_signature = lease.signature()
        if _file_sha256(lease.read_path) != _STREAM_CHECKPOINT_SHA or lease.signature() != expected_signature:
            return False
        embedding = model.get_submodule("thinker.model.embed_tokens")
        if (
            not isinstance(embedding, torch.nn.Embedding)
            or embedding.max_norm is not None
            or embedding.scale_grad_by_freq
            or embedding.sparse
            or tuple(embedding.parametrizations.weight.original.shape) != _GATHER_EMBEDDING_SHAPE
        ):
            return False
        entries, spans, owners = [], [], set()
        with safe_open(str(lease.read_path), framework="pt", device="cpu") as source:
            keys = set(source.keys())
            for name, module in model.named_modules(remove_duplicate=False):
                if not parametrize.is_parametrized(module):
                    continue
                for attr, chain in module.parametrizations.items():
                    owner = (id(module), attr)
                    if owner in owners:
                        return False
                    owners.add(owner)
                    key = name + "." + attr
                    value = chain.original
                    if (
                        key not in keys
                        or value.dtype != torch.bfloat16
                        or value.device.type != "cpu"
                        or not value.is_contiguous()
                    ):
                        return False
                    item = source.get_slice(key)
                    if item.get_dtype() != "BF16" or tuple(item.get_shape()) != tuple(value.shape):
                        return False
                    start = value.data_ptr()
                    spans.append((start, start + value.numel() * value.element_size()))
                    entries.append((chain, chain[0], key, value))
            if len(entries) != _STREAM_PARAMETER_COUNT or keys != {e[2] for e in entries}:
                return False
        ordered = sorted(spans)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])) or lease.signature() != expected_signature:
            return False
    except (OSError, KeyError, AttributeError, ValueError, RuntimeError):
        return False

    def check_checkpoint():
        try:
            unchanged = lease.signature() == expected_signature
        except OSError:
            unchanged = False
        if not unchanged:
            raise ModuleError("InvalidModel", "streaming checkpoint changed during inference")

    def read_weight(key):
        check_checkpoint()
        with safe_open(str(lease.read_path), framework="pt", device="cpu") as source:
            check_checkpoint()
            result = source.get_tensor(key).to(dtype=torch.float32)
            check_checkpoint()
            return result

    def make_forward(key):
        def forward(component, unused):
            if not torch.is_inference_mode_enabled():
                raise RuntimeError("streamed alignment weights require inference mode")
            return read_weight(key)

        return forward

    def embedding_forward(self, indices):
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("streamed alignment weights require inference mode")
        check_checkpoint()
        with safe_open(str(lease.read_path), framework="pt", device="cpu") as source:
            check_checkpoint()
            weight = source.get_tensor("thinker.model.embed_tokens.weight")
            rows = torch.nn.functional.embedding(
                indices,
                weight,
                self.padding_idx,
                None,
                self.norm_type,
                False,
                False,
            )
            result = rows.to(dtype=torch.float32)
            check_checkpoint()
            return result

    changed = []
    changed_classes = []
    original_embedding_forward = embedding.forward
    try:
        classes = {}
        for module in list(model.modules()):
            if isinstance(module, PreTrainedModel):
                base = type(module)
                if base not in classes:
                    classes[base] = type(
                        "_StreamCPU" + base.__name__,
                        (base,),
                        {"device": property(lambda self: torch.device("cpu"))},
                    )
                changed_classes.append((module, base))
                module.__class__ = classes[base]
        for chain, component, key, old in entries:
            changed.append((chain, component, old, component.forward))
            component.forward = MethodType(make_forward(key), component)
            chain.original = torch.nn.Parameter(
                torch.empty(tuple(old.shape), dtype=torch.bfloat16, device="meta"),
                requires_grad=False,
            )
        embedding.forward = MethodType(embedding_forward, embedding)
    except Exception:
        embedding.forward = original_embedding_forward
        for chain, component, old, forward in reversed(changed):
            chain.original = old
            component.forward = forward
        for module, base in reversed(changed_classes):
            module.__class__ = base
        return False
    return True


def load_cpu_model(model, *, asr: bool = False, bf16_storage: str | None = None) -> None:
    """Directly load vendor Qwen ASR or ForcedAligner on CPU with float32 / optional BF16 storage."""
    import torch

    threads = os.environ.get("KOEAXIS_CPU_THREADS")
    if threads is not None:
        if (
            not threads.isascii()
            or not threads.isdecimal()
            or len(threads) > 10
            or not 1 <= int(threads) <= (os.cpu_count() or 1)
        ):
            raise ModuleError("InvalidConfig", "KOEAXIS_CPU_THREADS must be an integer in 1..os.cpu_count()")
        torch.set_num_threads(int(threads))
    factory = (
        vendor_qwen.get_qwen3_asr_model_class()
        if asr
        else vendor_qwen.get_qwen3_forced_aligner_class()
    )
    stream = not asr and _stream_storage_eligible(model, bf16_storage=bf16_storage)
    kwargs = {
        "dtype": torch.bfloat16 if stream else torch.float32,
        "device_map": "cpu",
        "cache_dir": model.model_cache_dir,
        "local_files_only": model.local_files_only,
    }
    if stream:
        kwargs["low_cpu_mem_usage"] = True
    if getattr(model, "_stage_attn_implementation", None):
        kwargs["attn_implementation"] = model._stage_attn_implementation
    if asr:
        kwargs.update(max_inference_batch_size=model.batch_size, max_new_tokens=model.max_new_tokens)
    with model_runtime.offline_model_loading(model.local_files_only):
        loaded = factory.from_pretrained(model.model_name, **kwargs)
        if stream:
            fallback = False
            try:
                _stream_float32_parameters(loaded.model, torch)
                setting = (
                    os.environ.get("KOEAXIS_ALIGN_BF16_STORAGE", "1")
                    if bf16_storage is None
                    else bf16_storage
                )
                if setting == "3":
                    if not _stream_mapped_parameters(
                        loaded.model,
                        Path(model.model_name) / "model.safetensors",
                        torch,
                    ):
                        _gather_bf16_embedding(loaded.model, torch)
                elif setting == "2":
                    _gather_bf16_embedding(loaded.model, torch)
                gc.collect()
                _trim_linux_heap()
            except ModuleError as exc:
                if exc.error.get("category") != "InvalidModel":
                    raise
                LOGGER.warning("BF16 streaming storage validation failed (%s); falling back to float32", exc)
                loaded = None
                fallback = True
            if fallback:
                gc.collect()
                _trim_linux_heap()
                kwargs.pop("low_cpu_mem_usage", None)
                kwargs["dtype"] = torch.float32
                loaded = factory.from_pretrained(model.model_name, **kwargs)
        model._model = loaded


def load_model(
    model,
    *,
    device: str = "cuda",
    asr: bool = False,
    proxy_factory=None,
    stage_isolation: bool | None = None,
    bf16_storage: str | None = None,
) -> None:
    """Load an ASR or Aligner wrapper on CUDA (in-process) or CPU (isolated worker or float32)."""
    if device != "cpu":
        model.load()
        return
    from modules.official.resource_runtime import stage_process

    isolated = stage_process.is_enabled() if stage_isolation is None else bool(stage_isolation)
    if isolated:
        factory = proxy_factory or stage_process.ModelProxy
        model._model = factory(model, asr=asr)
        model._stage_subprocess = True
        return
    load_cpu_model(model, asr=asr, bf16_storage=bf16_storage)


def close_model(model, *, device: str = "cuda") -> None:
    """Release an ASR or Aligner wrapper without probing CUDA on CPU."""
    if device == "cpu":
        if getattr(model, "_stage_subprocess", False):
            try:
                model._model.close()
            finally:
                model._model = None
                model._stage_subprocess = False
        else:
            model._model = None
    else:
        try:
            model.close()
        except Exception:
            pass
    del model
    gc.collect()
    if device == "cpu":
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
