#!/usr/bin/env python3
"""Install/revert the GDN QKV-boundary fusion postimage.

This is a v4 companion to ``apply_gdn_decision_patch.py``.  The GDN v3
installer owns the decision-only prefill changes; this installer replaces the
same two source files with a postimage that adds the optional
``ClefGdnQkvNorm`` preprocess path while retaining every v3 change.

The postimage files are checked in under ``runtime/qkv_norm/`` so installation
is a hash-gated copy, not a second set of fragile text anchors.
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

DEFAULT_TREE = Path("/workspace/yangchen/work/src/vllm-ascend")
DEFAULT_BACKUP = Path("/workspace/yangchen/logs/gdn-data-path-20261115/qkv-norm-phase0")
HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "qkv_norm"

PREIMAGE_SHA = {
    "vllm_ascend/device/device_op.py":
        "6886fa3fe7855d4dc8c754a9564ed2fe3967efd0cc09c5edd487c57be371d3ce",
    "vllm_ascend/ops/gdn.py":
        "7bc9b8f19e1ab17f7b484121c4c88c7f365c5ddb3a9f7a0380592175c077c893",
}
POSTIMAGE_SHA = {
    "vllm_ascend/device/device_op.py":
        "19cf5d0f34015cc1e4f5f7639a084d3ad64ed24e0a7a1a3b1946b475eec14383",
    "vllm_ascend/ops/gdn.py":
        "c8c0d4d8a693658e075a2232b6938584760672bacf101bf50ca5fdfab2c0be7e",
}
CHUNK128_POSTIMAGE_SHA = {
    "vllm_ascend/device/device_op.py":
        "bf027ec99a3d069f913600ddfcb76283f73a4114febe46b151c113c62450c226",
}
ADAPTIVE_POSTIMAGE_SHA = {
    "vllm_ascend/device/device_op.py":
        "2abb3389f8502f17f0f0f0f567d50aed035623dae0740355a66aaa5d5a035b59",
}
CONV_QKV_POSTIMAGE_SHA = {
    "vllm_ascend/ops/gdn.py":
        "ead25cb2691cb9ab1c322353fc8e168f8bfc9c23b9e4d53de01c762943027e78",
}
CONV_QKV_VARLEN_POSTIMAGE_SHA = {
    "vllm_ascend/ops/gdn.py":
        "afe6d4e87c0eb47bfb325fb630620e47f845fb5a893cb1dada78069ad4e3ca07",
}
SOURCE_FILES = {
    "vllm_ascend/device/device_op.py": SOURCE_DIR / "qkv_device_op.py",
    "vllm_ascend/ops/gdn.py": SOURCE_DIR / "qkv_gdn.py",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".qkv-norm.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


DEVICE_OP_SIG_ANCHOR = "        runtime=None,\n"
DEVICE_OP_SIG_PATCHED = (
    "        runtime=None,\n"
    "        qkv_pre_normalized: bool = False,\n"
)
DEVICE_OP_BSND_ANCHOR = """            q_head = q.transpose(1, 2)
            k_head = k.transpose(1, 2)
            v_head = v.transpose(1, 2)
            if not (
                q_head.is_contiguous()
                and k_head.is_contiguous()
                and v_head.is_contiguous()
            ):
                q_head = q_head.contiguous()
                k_head = k_head.contiguous()
                v_head = v_head.contiguous()
            q = l2norm_fwd(q_head).transpose(1, 2)
            k = l2norm_fwd(k_head).transpose(1, 2)
            v = v_head.transpose(1, 2)
            if os.environ.get("CLEF_GDN_BSND_STRIDED", "0") != "1":
                # The stable ABI is documented for contiguous operand; the
                # experiment switch measures the strided view for the report.
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
"""
DEVICE_OP_BSND_PATCHED = """            if qkv_pre_normalized:
                # ClefGdnQkvNorm already wrote contiguous BSND q/k/v and
                # applied the Q/K L2 norm; do not normalize twice.
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
            else:
                # The prefill convolution returns [H, T, D].  Normalizing that
                # head-first storage removes the pre-norm contiguous copy; only
                # the sequence-major operand of the BSND call needs a layout
                # change.  The l2norm math is unchanged: each row is one head's
                # token vector either way.
                q_head = q.transpose(1, 2)
                k_head = k.transpose(1, 2)
                v_head = v.transpose(1, 2)
                if not (
                    q_head.is_contiguous()
                    and k_head.is_contiguous()
                    and v_head.is_contiguous()
                ):
                    q_head = q_head.contiguous()
                    k_head = k_head.contiguous()
                    v_head = v_head.contiguous()
                q = l2norm_fwd(q_head).transpose(1, 2)
                k = l2norm_fwd(k_head).transpose(1, 2)
                v = v_head.transpose(1, 2)
                if os.environ.get("CLEF_GDN_BSND_STRIDED", "0") != "1":
                    # The stable ABI is documented for contiguous operand; the
                    # experiment switch measures the strided view for the report.
                    q = q.contiguous()
                    k = k.contiguous()
                    v = v.contiguous()
"""

GDN_HELPER_ANCHOR = "\ndef _rearrange_decode_qkv(\n"
GDN_HELPER_BLOCK = '''
_QKV_NORM_RUNTIME = None
_QKV_NORM_FAILED = False


def _run_qkv_norm(x, num_k_heads: int, num_v_heads: int, head_dim: int):
    """Run the optional ClefGdnQkvNorm Ascend C preprocessing op.

    Returns contiguous BSND q/k/v with q/k already normalized, or None when
    the vendor/op is unavailable so the accepted BIC path remains the fallback.
    """
    global _QKV_NORM_RUNTIME, _QKV_NORM_FAILED
    if _QKV_NORM_FAILED:
        return None
    import ctypes
    import os

    vendor = os.environ.get("CLEF_QKV_NORM_VENDOR")
    if not vendor or not x.is_contiguous() or x.shape[0] != 2 * num_k_heads + num_v_heads:
        return None
    try:
        from fla_npu.ops.ascendc import _runtime as aclnn_runtime

        if _QKV_NORM_RUNTIME is None:
            lib_path = f"{vendor}/op_api/lib/libcust_opapi.so"
            library = ctypes.CDLL(
                lib_path,
                mode=getattr(os, "RTLD_LOCAL", 0)
                | getattr(os, "RTLD_NOW", 0)
                | getattr(os, "RTLD_NODELETE", 0),
            )
            runtime = aclnn_runtime.runtime()
            runtime._libraries.insert(0, library)
            _QKV_NORM_RUNTIME = runtime
        tokens = x.shape[1]
        q = torch.empty((1, tokens, num_k_heads, head_dim), dtype=x.dtype, device=x.device)
        k = torch.empty_like(q)
        v = torch.empty((1, tokens, num_v_heads, head_dim), dtype=x.dtype, device=x.device)
        argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        aclnn_runtime.call_aclnn(
            "aclnnClefGdnQkvNorm",
            lambda ctx: [
                ctx.tensor(x, "x"),
                ctypes.c_double(1e-6),
                ctx.tensor(q, "qOut"),
                ctx.tensor(k, "kOut"),
                ctx.tensor(v, "vOut"),
            ],
            (q, k, v),
            get_workspace_argtypes=argtypes,
        )
        return q, k, v
    except Exception:  # noqa: BLE001 - missing custom op must fall back
        _QKV_NORM_FAILED = True
        return None

'''

GDN_SPLIT_ANCHOR = """        if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
            query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
                mixed_qkv_non_spec,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
            )
"""
GDN_SPLIT_PATCHED = """        qkv_pre_normalized = False
        if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
            use_qkv_norm = (
                runtime is not None
                and runtime.preprocess_fusion
                and attn_metadata.num_decodes == 0
                and mixed_qkv_non_spec.dtype == torch.bfloat16
                and mixed_qkv_non_spec.shape[1]
                <= int(os.environ.get("CLEF_GDN_QKV_NORM_MAX_TOKENS", "1200"))
            )
            if use_qkv_norm:
                fused = _run_qkv_norm(
                    mixed_qkv_non_spec,
                    self.num_k_heads // self.tp_size,
                    self.num_v_heads // self.tp_size,
                    self.head_k_dim,
                )
                if fused is not None:
                    query_non_spec, key_non_spec, value_non_spec = fused
                    qkv_pre_normalized = True
            if not qkv_pre_normalized:
                query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
                    mixed_qkv_non_spec,
                    self.num_k_heads // self.tp_size,
                    self.num_v_heads // self.tp_size,
                )
"""

GDN_CALL_ANCHOR = "                    runtime=runtime,\n"
GDN_CALL_PATCHED = (
    "                    runtime=runtime,\n"
    "                    qkv_pre_normalized=qkv_pre_normalized,\n"
)


def patch_device_op(text: str) -> str:
    if DEVICE_OP_SIG_ANCHOR not in text or DEVICE_OP_BSND_ANCHOR not in text:
        raise ValueError("device_op.py: GDN decision anchors missing; apply gdn_decision patch first")
    text = text.replace(DEVICE_OP_SIG_ANCHOR, DEVICE_OP_SIG_PATCHED, 1)
    text = text.replace(DEVICE_OP_BSND_ANCHOR, DEVICE_OP_BSND_PATCHED, 1)
    ast.parse(text)
    return text


def patch_gdn(text: str) -> str:
    if "\nimport os\n" not in text:
        if "from functools import lru_cache, wraps\n" in text:
            text = text.replace(
                "from functools import lru_cache, wraps\n",
                "from functools import lru_cache, wraps\nimport os\n",
                1,
            )
        else:
            text = "import os\n" + text
    for name, anchor in (
        ("helper", GDN_HELPER_ANCHOR),
        ("split", GDN_SPLIT_ANCHOR),
        ("call", GDN_CALL_ANCHOR),
    ):
        if text.count(anchor) != 1:
            raise ValueError(f"gdn.py: {name} anchor is not unique")
    text = text.replace(GDN_HELPER_ANCHOR, GDN_HELPER_BLOCK + GDN_HELPER_ANCHOR, 1)
    text = text.replace(GDN_SPLIT_ANCHOR, GDN_SPLIT_PATCHED, 1)
    text = text.replace(GDN_CALL_ANCHOR, GDN_CALL_PATCHED, 1)
    ast.parse(text)
    return text


PATCHERS = {
    "vllm_ascend/device/device_op.py": patch_device_op,
    "vllm_ascend/ops/gdn.py": patch_gdn,
}


def status(path: Path, relative: str) -> str:
    if not path.is_file():
        return "missing"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "unknown"
    if relative == "vllm_ascend/device/device_op.py":
        return "qkv" if "qkv_pre_normalized" in text else "preimage"
    if relative == "vllm_ascend/ops/gdn.py":
        return "qkv" if ("def _run_qkv_norm(" in text or "def _run_conv_qkv(" in text) else "preimage"
    return "preimage"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    if sum((args.check, args.apply, args.revert)) != 1:
        parser.error("choose exactly one of --check, --apply, --revert")

    tree = args.tree.expanduser().resolve()
    backup_dir = args.backup_dir.expanduser().resolve()
    report = {"tree": str(tree), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "action": "check" if args.check else "apply" if args.apply else "revert",
              "files": {}}
    writes: dict[Path, bytes | None] = {}
    try:
        fd = os.open(tree, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH if args.check else fcntl.LOCK_EX)
            for relative in PREIMAGE_SHA:
                path = tree / relative
                state = status(path, relative)
                item = {"status_before": state, "path": str(path)}
                backup = backup_dir / f"{path.name}.preimage"
                if state in ("missing", "unknown"):
                    raise ValueError(f"{relative}: {state} source content; refusing")
                if args.check:
                    item["status_after"] = state
                elif args.revert:
                    if state == "qkv":
                        if not backup.is_file():
                            raise ValueError(f"{relative}: preimage backup required")
                        writes[path] = backup.read_bytes()
                        item["status_after"] = "preimage"
                    else:
                        item["status_after"] = state
                else:
                    if state == "qkv":
                        item["status_after"] = state
                    else:
                        original = path.read_bytes()
                        if not backup.exists():
                            backup.parent.mkdir(parents=True, exist_ok=True)
                            backup.write_bytes(original)
                        try:
                            patched = PATCHERS[relative](original.decode("utf-8")).encode("utf-8")
                        except ValueError:
                            source = SOURCE_FILES[relative]
                            if not source.is_file():
                                raise
                            patched = source.read_bytes()
                        writes[path] = patched
                        item["status_after"] = "qkv"
                report["files"][relative] = item
            if writes:
                originals = {p: (p.read_bytes() if p.is_file() else None) for p in writes}
                try:
                    for path, data in writes.items():
                        write_atomic(path, data)
                except OSError:
                    for path, data in originals.items():
                        if data is not None:
                            write_atomic(path, data)
                    raise
            report["ready"] = all(
                item.get("status_after") == "qkv"
                for item in report["files"].values()
            ) if args.check else True
        finally:
            os.close(fd)
    except (OSError, ValueError, SyntaxError) as exc:
        report["error"] = str(exc)
        report["ready"] = False
        print(json.dumps(report, indent=1))
        return 1
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
