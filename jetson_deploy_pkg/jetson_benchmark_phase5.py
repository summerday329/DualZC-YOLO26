#!/usr/bin/env python3
"""
Phase 5: Jetson Orin Nano Super 8GB TensorRT Dual-Static-Engine Zero-Copy Benchmark Suite
- Zero extra pip deps beyond JetPack built-in: tensorrt, numpy, libcudart.so, tegrastats
- Automatically builds FP32 / FP16 / calibrated INT8 engines (cached to disk)
- Generates Paper Table D-1 (Latency/FPS/Quantization), Table D-2 (Yield-Power/FPS-per-W/Temp),
  and Table D-3 (Multi-Camera Concurrency Drop% & P99 Tail Latency) in UTF-8 .txt & .json.
"""

import argparse
import ctypes
import glob
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import tensorrt as trt
except ImportError as exc:
    sys.exit(
        f"[ERROR] Failed to import tensorrt ({exc}).\n"
        "Please run with the Jetson system Python (e.g., sudo /usr/bin/python3 jetson_benchmark_phase5.py)."
    )


# ==============================================================================
# ==============================================================================
CUDA_MEMCPY_H2D = 1
CUDA_MEMCPY_D2H = 2
CUDA_MEMCPY_D2D = 3


class CudaRT:
    def __init__(self):
        lib = None
        candidates = [
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
            *sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*")),
            "/usr/lib/aarch64-linux-gnu/libcudart.so",
        ]
        for path in candidates:
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not locate libcudart.so; ensure CUDA Runtime is installed.")
        self.lib = lib
        self._bind_signatures()

    def _bind_signatures(self):
        c_vp = ctypes.c_void_p
        p_vp = ctypes.POINTER(ctypes.c_void_p)
        c_sz = ctypes.c_size_t
        c_i = ctypes.c_int
        c_ui = ctypes.c_uint

        self.lib.cudaMalloc.argtypes = [p_vp, c_sz]
        self.lib.cudaMalloc.restype = c_i

        self.lib.cudaFree.argtypes = [c_vp]
        self.lib.cudaFree.restype = c_i

        self.lib.cudaHostAlloc.argtypes = [p_vp, c_sz, c_ui]
        self.lib.cudaHostAlloc.restype = c_i

        self.lib.cudaFreeHost.argtypes = [c_vp]
        self.lib.cudaFreeHost.restype = c_i

        self.lib.cudaMemcpy.argtypes = [c_vp, c_vp, c_sz, c_i]
        self.lib.cudaMemcpy.restype = c_i

        self.lib.cudaMemcpyAsync.argtypes = [c_vp, c_vp, c_sz, c_i, c_vp]
        self.lib.cudaMemcpyAsync.restype = c_i

        self.lib.cudaStreamCreate.argtypes = [p_vp]
        self.lib.cudaStreamCreate.restype = c_i

        self.lib.cudaStreamSynchronize.argtypes = [c_vp]
        self.lib.cudaStreamSynchronize.restype = c_i

        self.lib.cudaStreamDestroy.argtypes = [c_vp]
        self.lib.cudaStreamDestroy.restype = c_i

        self.lib.cudaEventCreate.argtypes = [p_vp]
        self.lib.cudaEventCreate.restype = c_i

        self.lib.cudaEventRecord.argtypes = [c_vp, c_vp]
        self.lib.cudaEventRecord.restype = c_i

        self.lib.cudaEventSynchronize.argtypes = [c_vp]
        self.lib.cudaEventSynchronize.restype = c_i

        self.lib.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), c_vp, c_vp]
        self.lib.cudaEventElapsedTime.restype = c_i

        self.lib.cudaEventDestroy.argtypes = [c_vp]
        self.lib.cudaEventDestroy.restype = c_i

    @staticmethod
    def _chk(err: int, op: str):
        if err != 0:
            raise RuntimeError(f"CUDA error {err} during {op}")

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        self._chk(self.lib.cudaMalloc(ctypes.byref(ptr), max(16, int(nbytes))), "cudaMalloc")
        return int(ptr.value)

    def free(self, ptr: int):
        if ptr:
            self.lib.cudaFree(ctypes.c_void_p(ptr))

    def host_alloc_array(self, shape: tuple, dtype: np.dtype):
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        ptr = ctypes.c_void_p()
        self._chk(self.lib.cudaHostAlloc(ctypes.byref(ptr), max(16, nbytes), 0), "cudaHostAlloc")
        buf = (ctypes.c_ubyte * nbytes).from_address(int(ptr.value))
        arr = np.frombuffer(buf, dtype=dtype).reshape(shape)
        return arr, int(ptr.value)

    def free_host(self, ptr: int):
        if ptr:
            self.lib.cudaFreeHost(ctypes.c_void_p(ptr))

    def memcpy_h2d_sync(self, dst_dev: int, src_arr: np.ndarray):
        src_arr = np.ascontiguousarray(src_arr)
        self._chk(
            self.lib.cudaMemcpy(
                ctypes.c_void_p(dst_dev),
                ctypes.c_void_p(src_arr.ctypes.data),
                src_arr.nbytes,
                CUDA_MEMCPY_H2D,
            ),
            "cudaMemcpy H2D",
        )

    def memcpy_h2d_async(self, dst_dev: int, src_ptr: int, nbytes: int, stream: int):
        self._chk(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_dev),
                ctypes.c_void_p(src_ptr),
                nbytes,
                CUDA_MEMCPY_H2D,
                ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync H2D",
        )

    def memcpy_d2h_async(self, dst_ptr: int, src_dev: int, nbytes: int, stream: int):
        self._chk(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptr),
                ctypes.c_void_p(src_dev),
                nbytes,
                CUDA_MEMCPY_D2H,
                ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync D2H",
        )

    def create_stream(self) -> int:
        s = ctypes.c_void_p()
        self._chk(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return int(s.value)

    def sync_stream(self, stream: int):
        self._chk(self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)), "cudaStreamSynchronize")

    def destroy_stream(self, stream: int):
        if stream:
            self.lib.cudaStreamDestroy(ctypes.c_void_p(stream))

    def create_event(self) -> int:
        e = ctypes.c_void_p()
        self._chk(self.lib.cudaEventCreate(ctypes.byref(e)), "cudaEventCreate")
        return int(e.value)

    def record_event(self, event: int, stream: int):
        self._chk(
            self.lib.cudaEventRecord(ctypes.c_void_p(event), ctypes.c_void_p(stream)),
            "cudaEventRecord",
        )

    def sync_event(self, event: int):
        self._chk(self.lib.cudaEventSynchronize(ctypes.c_void_p(event)), "cudaEventSynchronize")

    def elapsed_ms(self, start_ev: int, end_ev: int) -> float:
        ms = ctypes.c_float(0.0)
        self._chk(
            self.lib.cudaEventElapsedTime(
                ctypes.byref(ms), ctypes.c_void_p(start_ev), ctypes.c_void_p(end_ev)
            ),
            "cudaEventElapsedTime",
        )
        return float(ms.value)

    def destroy_event(self, event: int):
        if event:
            self.lib.cudaEventDestroy(ctypes.c_void_p(event))


# ==============================================================================
# ==============================================================================
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def trt_dtype_to_np(dt) -> np.dtype:
    mapping = {
        trt.DataType.FLOAT: np.float32,
        trt.DataType.HALF: np.float16,
        trt.DataType.INT8: np.int8,
        trt.DataType.INT32: np.int32,
        trt.DataType.BOOL: np.bool_,
    }
    if hasattr(trt.DataType, "INT64"):
        mapping[trt.DataType.INT64] = np.int64
    return np.dtype(mapping[dt])


class ArrayEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, cuda: CudaRT, samples: np.ndarray, cache_path: Path):
        super().__init__()
        self.cuda = cuda
        self.samples = samples
        self.cache_path = cache_path
        self.idx = 0
        self.batch_size = 1
        sample0 = self._get_fp32_sample(0)
        self.nbytes = sample0.nbytes
        self.d_input = self.cuda.malloc(self.nbytes)

    def _get_fp32_sample(self, i: int) -> np.ndarray:
        x = self.samples[i : i + 1]
        if x.dtype == np.uint8:
            return np.ascontiguousarray(x.astype(np.float32) / 255.0)
        return np.ascontiguousarray(x.astype(np.float32))

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_batch(self, names):
        if self.idx >= len(self.samples):
            return None
        batch = self._get_fp32_sample(self.idx)
        self.idx += 1
        self.cuda.memcpy_h2d_sync(self.d_input, batch)
        return [self.d_input]

    def read_calibration_cache(self):
        if self.cache_path.exists():
            return self.cache_path.read_bytes()
        return None

    def write_calibration_cache(self, cache):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_bytes(cache)

    def close(self):
        self.cuda.free(self.d_input)
        self.d_input = 0


def build_or_load_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    cuda: CudaRT,
    calib_samples: np.ndarray = None,
    fp16_io_names: tuple = (),
    workspace_mb: int = 1024,
):
    runtime = trt.Runtime(TRT_LOGGER)
    if engine_path.exists():
        engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is not None:
            return engine

    builder = trt.Builder(TRT_LOGGER)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed ({onnx_path.name}): " + " | ".join(errs))

    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
    else:
        config.max_workspace_size = workspace_mb * (1 << 20)

    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)

    if precision in ("fp16", "int8") and fp16_io_names:
        for i in range(network.num_inputs):
            t = network.get_input(i)
            if t.name in fp16_io_names:
                t.dtype = trt.DataType.HALF
        for i in range(network.num_outputs):
            t = network.get_output(i)
            if t.name in fp16_io_names:
                t.dtype = trt.DataType.HALF

    calibrator = None
    if precision == "int8":
        if calib_samples is None:
            raise ValueError(f"Calibration samples are required for INT8 engine build: {onnx_path.name}")
        config.set_flag(trt.BuilderFlag.INT8)
        calib_cache = engine_path.with_suffix(".calib")
        calibrator = ArrayEntropyCalibrator(cuda, calib_samples, calib_cache)
        config.int8_calibrator = calibrator

    try:
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT build_serialized_network returned None: {onnx_path.name} ({precision})")
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        engine_path.write_bytes(bytes(serialized))
        engine = runtime.deserialize_cuda_engine(bytes(serialized))
        return engine
    finally:
        if calibrator is not None:
            calibrator.close()


class TRTEngineRunner:
    def __init__(self, engine, cuda: CudaRT, external_device_ptrs: dict = None):
        self.engine = engine
        self.cuda = cuda
        self.context = engine.create_execution_context()
        self.external_device_ptrs = external_device_ptrs or {}

        self.inputs = []
        self.outputs = []
        self.shapes = {}
        self.dtypes = {}
        self.nbytes = {}
        self.device_ptrs = {}
        self.owned_ptrs = []

        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            shape = tuple(engine.get_tensor_shape(name))
            dt = trt_dtype_to_np(engine.get_tensor_dtype(name))
            nb = int(np.prod(shape)) * dt.itemsize

            self.shapes[name] = shape
            self.dtypes[name] = dt
            self.nbytes[name] = nb

            if name in self.external_device_ptrs:
                ptr = self.external_device_ptrs[name]
            else:
                ptr = self.cuda.malloc(nb)
                self.owned_ptrs.append(ptr)

            self.device_ptrs[name] = ptr
            self.context.set_tensor_address(name, ptr)
            if mode == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)

    def enqueue(self, stream: int):
        ok = self.context.execute_async_v3(stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

    def close(self):
        for ptr in self.owned_ptrs:
            self.cuda.free(ptr)
        self.owned_ptrs.clear()
        self.context = None
        self.engine = None


class StaticSinglePipeline:
    def __init__(self, engine, cuda: CudaRT):
        self.cuda = cuda
        self.stream = cuda.create_stream()
        self.runner = TRTEngineRunner(engine, cuda)
        self.in_name = self.runner.inputs[0]
        self.out_name = self.runner.outputs[0]
        self.h_in, self.h_in_ptr = cuda.host_alloc_array(self.runner.shapes[self.in_name], self.runner.dtypes[self.in_name])
        self.h_out, self.h_out_ptr = cuda.host_alloc_array(self.runner.shapes[self.out_name], self.runner.dtypes[self.out_name])

    def infer_one(self, frame_fp32: np.ndarray, include_io: bool = True):
        if include_io:
            np.copyto(self.h_in, frame_fp32)
            self.cuda.memcpy_h2d_async(self.runner.device_ptrs[self.in_name], self.h_in_ptr, self.runner.nbytes[self.in_name], self.stream)
        self.runner.enqueue(self.stream)
        if include_io:
            self.cuda.memcpy_d2h_async(self.h_out_ptr, self.runner.device_ptrs[self.out_name], self.runner.nbytes[self.out_name], self.stream)
        self.cuda.sync_stream(self.stream)
        return self.h_out

    def close(self):
        self.runner.close()
        self.cuda.free_host(self.h_in_ptr)
        self.cuda.free_host(self.h_out_ptr)
        self.cuda.destroy_stream(self.stream)


class DualZeroCopyPipeline:
    def __init__(self, s1_engine, s2_engine, cuda: CudaRT):
        self.cuda = cuda
        self.stream = cuda.create_stream()
        self.s1 = TRTEngineRunner(s1_engine, cuda)
        assert "f4_enhanced" in self.s1.device_ptrs and "exit_prob" in self.s1.device_ptrs
        d_f4 = self.s1.device_ptrs["f4_enhanced"]
        self.s2 = TRTEngineRunner(s2_engine, cuda, external_device_ptrs={"f4_enhanced": d_f4})

        assert self.s1.nbytes["f4_enhanced"] == self.s2.nbytes["f4_enhanced"], (
            f"Zero-copy mismatch: S1={self.s1.nbytes['f4_enhanced']}B vs S2={self.s2.nbytes['f4_enhanced']}B"
        )
        assert self.s1.dtypes["f4_enhanced"] == self.s2.dtypes["f4_enhanced"]

        self.f4_nbytes = self.s1.nbytes["f4_enhanced"]
        self.f4_dtype = str(self.s1.dtypes["f4_enhanced"])

        self.in_name = self.s1.inputs[0]
        self.out_name = self.s2.outputs[0]
        self.h_in, self.h_in_ptr = cuda.host_alloc_array(self.s1.shapes[self.in_name], self.s1.dtypes[self.in_name])
        self.h_prob, self.h_prob_ptr = cuda.host_alloc_array(self.s1.shapes["exit_prob"], self.s1.dtypes["exit_prob"])
        self.h_out, self.h_out_ptr = cuda.host_alloc_array(self.s2.shapes[self.out_name], self.s2.dtypes[self.out_name])

    def run_stage1_only(self, frame_fp32: np.ndarray, include_io: bool = True) -> float:
        if include_io:
            np.copyto(self.h_in, frame_fp32)
            self.cuda.memcpy_h2d_async(self.s1.device_ptrs[self.in_name], self.h_in_ptr, self.s1.nbytes[self.in_name], self.stream)
        self.s1.enqueue(self.stream)
        self.cuda.memcpy_d2h_async(self.h_prob_ptr, self.s1.device_ptrs["exit_prob"], self.s1.nbytes["exit_prob"], self.stream)
        self.cuda.sync_stream(self.stream)
        return float(self.h_prob.flat[0])

    def run_stage2_only(self, include_io: bool = True):
        self.s2.enqueue(self.stream)
        if include_io:
            self.cuda.memcpy_d2h_async(self.h_out_ptr, self.s2.device_ptrs[self.out_name], self.s2.nbytes[self.out_name], self.stream)
        self.cuda.sync_stream(self.stream)
        return self.h_out

    def infer_one(self, frame_fp32: np.ndarray, tau: float, force_stage2=None, include_io: bool = True):
        prob = self.run_stage1_only(frame_fp32, include_io=include_io)
        go_s2 = (prob >= tau) if force_stage2 is None else bool(force_stage2)
        if go_s2:
            self.run_stage2_only(include_io=include_io)
        return prob, go_s2

    def extract_f4_samples(self, imgs_u8: np.ndarray) -> np.ndarray:
        h_f4, h_f4_ptr = self.cuda.host_alloc_array(self.s1.shapes["f4_enhanced"], self.s1.dtypes["f4_enhanced"])
        feats = []
        try:
            for i in range(len(imgs_u8)):
                x = np.ascontiguousarray(imgs_u8[i : i + 1].astype(np.float32) / 255.0)
                np.copyto(self.h_in, x)
                self.cuda.memcpy_h2d_async(self.s1.device_ptrs[self.in_name], self.h_in_ptr, self.s1.nbytes[self.in_name], self.stream)
                self.s1.enqueue(self.stream)
                self.cuda.memcpy_d2h_async(h_f4_ptr, self.s1.device_ptrs["f4_enhanced"], self.f4_nbytes, self.stream)
                self.cuda.sync_stream(self.stream)
                feats.append(h_f4.astype(np.float32).copy())
            return np.concatenate(feats, axis=0)
        finally:
            self.cuda.free_host(h_f4_ptr)

    def close(self):
        self.s2.close()
        self.s1.close()
        self.cuda.free_host(self.h_in_ptr)
        self.cuda.free_host(self.h_prob_ptr)
        self.cuda.free_host(self.h_out_ptr)
        self.cuda.destroy_stream(self.stream)


class IndependentCascadePipeline:
    def __init__(self, mnv3_engine, m0_engine, cuda: CudaRT):
        self.cuda = cuda
        self.stream = cuda.create_stream()
        self.s1 = TRTEngineRunner(mnv3_engine, cuda)
        self.s2 = TRTEngineRunner(m0_engine, cuda)
        self.in1 = self.s1.inputs[0]
        self.out1 = self.s1.outputs[0]
        self.in2 = self.s2.inputs[0]
        self.out2 = self.s2.outputs[0]

        self.h_in, self.h_in_ptr = cuda.host_alloc_array(self.s1.shapes[self.in1], self.s1.dtypes[self.in1])
        self.h_prob, self.h_prob_ptr = cuda.host_alloc_array(self.s1.shapes[self.out1], self.s1.dtypes[self.out1])
        self.h_out, self.h_out_ptr = cuda.host_alloc_array(self.s2.shapes[self.out2], self.s2.dtypes[self.out2])

    def run_stage1_only(self, frame_fp32: np.ndarray, include_io: bool = True) -> float:
        if include_io:
            np.copyto(self.h_in, frame_fp32)
            self.cuda.memcpy_h2d_async(self.s1.device_ptrs[self.in1], self.h_in_ptr, self.s1.nbytes[self.in1], self.stream)
        self.s1.enqueue(self.stream)
        self.cuda.memcpy_d2h_async(self.h_prob_ptr, self.s1.device_ptrs[self.out1], self.s1.nbytes[self.out1], self.stream)
        self.cuda.sync_stream(self.stream)
        return float(self.h_prob.flat[0])

    def run_stage2_only(self, frame_fp32: np.ndarray, include_io: bool = True):
        if include_io:
            self.cuda.memcpy_h2d_async(self.s2.device_ptrs[self.in2], self.h_in_ptr, self.s2.nbytes[self.in2], self.stream)
        self.s2.enqueue(self.stream)
        if include_io:
            self.cuda.memcpy_d2h_async(self.h_out_ptr, self.s2.device_ptrs[self.out2], self.s2.nbytes[self.out2], self.stream)
        self.cuda.sync_stream(self.stream)
        return self.h_out

    def infer_one(self, frame_fp32: np.ndarray, tau: float, force_stage2=None, include_io: bool = True):
        prob = self.run_stage1_only(frame_fp32, include_io=include_io)
        go_s2 = (prob >= tau) if force_stage2 is None else bool(force_stage2)
        if go_s2:
            self.run_stage2_only(frame_fp32, include_io=include_io)
        return prob, go_s2

    def close(self):
        self.s2.close()
        self.s1.close()
        self.cuda.free_host(self.h_in_ptr)
        self.cuda.free_host(self.h_prob_ptr)
        self.cuda.free_host(self.h_out_ptr)
        self.cuda.destroy_stream(self.stream)


# ==============================================================================
# ==============================================================================
class TegraStatsMonitor:
    RE_VDD_IN = re.compile(r"VDD_IN\s+(\d+)mW")
    RE_VDD_GPU = re.compile(r"VDD_CPU_GPU_CV\s+(\d+)mW")
    RE_GR3D = re.compile(r"GR3D_FREQ\s+(\d+)%")
    RE_GPU_TEMP = re.compile(r"gpu@([0-9.]+)C")
    RE_TJ_TEMP = re.compile(r"tj@([0-9.]+)C")

    def __init__(self, interval_ms: int = 250):
        self.interval_ms = interval_ms
        self.proc = None
        self.thread = None
        self.stop_evt = threading.Event()
        self.samples = []

    def start(self):
        self.samples.clear()
        self.stop_evt.clear()
        try:
            self.proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except FileNotFoundError:
            self.proc = None
            return
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        if self.proc is None or self.proc.stdout is None:
            return
        for line in self.proc.stdout:
            if self.stop_evt.is_set():
                break
            rec = {}
            m = self.RE_VDD_IN.search(line)
            if m:
                rec["vdd_in_w"] = int(m.group(1)) / 1000.0
            m = self.RE_VDD_GPU.search(line)
            if m:
                rec["vdd_gpu_w"] = int(m.group(1)) / 1000.0
            m = self.RE_GR3D.search(line)
            if m:
                rec["gr3d_pct"] = float(m.group(1))
            m = self.RE_GPU_TEMP.search(line)
            if m:
                rec["gpu_c"] = float(m.group(1))
            m = self.RE_TJ_TEMP.search(line)
            if m:
                rec["tj_c"] = float(m.group(1))
            if rec:
                self.samples.append(rec)

    def stop(self) -> dict:
        self.stop_evt.set()
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None

        def _mean(key):
            vals = [s[key] for s in self.samples if key in s]
            return float(np.mean(vals)) if vals else -1.0

        def _max(key):
            vals = [s[key] for s in self.samples if key in s]
            return float(np.max(vals)) if vals else -1.0

        return {
            "n_samples": len(self.samples),
            "vdd_in_w": _mean("vdd_in_w"),
            "vdd_gpu_w": _mean("vdd_gpu_w"),
            "gr3d_pct": _mean("gr3d_pct"),
            "gpu_c_avg": _mean("gpu_c"),
            "gpu_c_max": _max("gpu_c"),
            "tj_c_max": _max("tj_c"),
        }


class ResultLogger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.log_path, "w", encoding="utf-8")

    def log(self, text: str = ""):
        print(text)
        self._file.write(text + "\n")
        self._file.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()


# ==============================================================================
# ==============================================================================
def benchmark_static_latency(pipe: StaticSinglePipeline, frames_f32: list, warmup: int = 50, iters: int = 400):
    n = len(frames_f32)
    for i in range(warmup):
        pipe.infer_one(frames_f32[i % n], include_io=True)

    lat_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        pipe.infer_one(frames_f32[i % n], include_io=True)
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(lat_ms))
    p99_ms = float(np.percentile(lat_ms, 99))
    return {
        "s1_ms": mean_ms,
        "s2_ms": 0.0,
        "worst_ms": mean_ms,
        "p99_ms": p99_ms,
        "fps_worst": 1000.0 / mean_ms,
    }


def benchmark_dynamic_latency(pipe, frames_f32: list, r_ok: float, r_def: float, test_exit_rate: float, warmup: int = 50, iters: int = 400):
    n = len(frames_f32)
    for i in range(warmup):
        pipe.infer_one(frames_f32[i % n], tau=0.5, force_stage2=(i % 2 == 0), include_io=True)

    s1_ms_arr = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        pipe.infer_one(frames_f32[i % n], tau=0.5, force_stage2=False, include_io=True)
        s1_ms_arr[i] = (time.perf_counter() - t0) * 1000.0

    worst_ms_arr = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        pipe.infer_one(frames_f32[i % n], tau=0.5, force_stage2=True, include_io=True)
        worst_ms_arr[i] = (time.perf_counter() - t0) * 1000.0

    r_exit_95 = 0.95 * r_ok + 0.05 * r_def
    rng = np.random.default_rng(42)
    flags_95 = rng.random(iters) >= r_exit_95
    mix95_arr = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        pipe.infer_one(frames_f32[i % n], tau=0.5, force_stage2=bool(flags_95[i]), include_io=True)
        mix95_arr[i] = (time.perf_counter() - t0) * 1000.0

    s1_mean = float(np.mean(s1_ms_arr))
    worst_mean = float(np.mean(worst_ms_arr))
    s2_delta = max(0.0, worst_mean - s1_mean)
    exp_test_ms = test_exit_rate * s1_mean + (1.0 - test_exit_rate) * worst_mean
    exp_95_ms = float(np.mean(mix95_arr))
    p99_95_ms = float(np.percentile(mix95_arr, 99))

    return {
        "s1_ms": s1_mean,
        "s2_ms": s2_delta,
        "worst_ms": worst_mean,
        "exp_test_ms": exp_test_ms,
        "exp_95_ms": exp_95_ms,
        "p99_95_ms": p99_95_ms,
        "fps_test": 1000.0 / exp_test_ms,
        "fps_95": 1000.0 / exp_95_ms,
    }


def benchmark_sustained_power(
    label: str,
    pipe,
    frames_f32: list,
    exit_prob_rate: float,
    duration_sec: float,
    is_static: bool = False,
):
    n = len(frames_f32)
    rng = np.random.default_rng(123)
    t_warm = time.perf_counter() + 2.0
    k = 0
    while time.perf_counter() < t_warm:
        if is_static:
            pipe.infer_one(frames_f32[k % n], include_io=True)
        else:
            pipe.infer_one(frames_f32[k % n], tau=0.5, force_stage2=(rng.random() >= exit_prob_rate), include_io=True)
        k += 1

    mon = TegraStatsMonitor(interval_ms=250)
    mon.start()
    t_start = time.perf_counter()
    t_end = t_start + duration_sec
    n_frames = 0
    n_s2 = 0
    while True:
        now = time.perf_counter()
        if now >= t_end:
            break
        if is_static:
            pipe.infer_one(frames_f32[n_frames % n], include_io=True)
            n_s2 += 1
        else:
            go_s2 = bool(rng.random() >= exit_prob_rate)
            pipe.infer_one(frames_f32[n_frames % n], tau=0.5, force_stage2=go_s2, include_io=True)
            if go_s2:
                n_s2 += 1
        n_frames += 1

    elapsed = time.perf_counter() - t_start
    stats = mon.stop()
    fps = n_frames / max(1e-6, elapsed)
    avg_ms = elapsed * 1000.0 / max(1, n_frames)
    vdd_in = stats["vdd_in_w"]
    fps_per_w = (fps / vdd_in) if vdd_in > 0 else -1.0

    return {
        "label": label,
        "frames": n_frames,
        "actual_exit_pct": (1.0 - n_s2 / max(1, n_frames)) * 100.0,
        "avg_ms": avg_ms,
        "fps": fps,
        "vdd_in_w": vdd_in,
        "vdd_gpu_w": stats["vdd_gpu_w"],
        "fps_per_w": fps_per_w,
        "gr3d_pct": stats["gr3d_pct"],
        "gpu_c_max": stats["gpu_c_max"],
        "tj_c_max": stats["tj_c_max"],
    }


def benchmark_multicam_concurrency(
    pipe,
    frames_f32: list,
    n_cams: int,
    fps_per_cam: float,
    exit_rate_95: float,
    duration_sec: float,
    is_static: bool = False,
):
    n_frames_pool = len(frames_f32)
    agg_target_fps = n_cams * fps_per_cam
    period_s = 1.0 / agg_target_fps
    q = queue.Queue(maxsize=max(4, n_cams * 2))

    stop_evt = threading.Event()
    produced = 0
    dropped = 0
    processed = 0
    e2e_lat_ms = []
    rng = np.random.default_rng(2026 + n_cams)

    def _producer():
        nonlocal produced, dropped
        t0 = time.perf_counter()
        t_stop = t0 + duration_sec
        idx = 0
        while True:
            target_t = t0 + idx * period_s
            now = time.perf_counter()
            if now >= t_stop:
                break
            if target_t > now:
                rem = target_t - now
                if rem > 0.0015:
                    time.sleep(rem - 0.001)
                while time.perf_counter() < target_t:
                    pass
            arr_t = time.perf_counter()
            if arr_t >= t_stop:
                break
            produced += 1
            go_s2 = True if is_static else bool(rng.random() >= exit_rate_95)
            try:
                q.put_nowait((idx % n_frames_pool, arr_t, go_s2))
            except queue.Full:
                dropped += 1
            idx += 1
        stop_evt.set()

    prod_th = threading.Thread(target=_producer, daemon=True)
    t_wall0 = time.perf_counter()
    prod_th.start()

    while True:
        try:
            f_idx, arr_t, go_s2 = q.get(timeout=0.05)
        except queue.Empty:
            if stop_evt.is_set():
                break
            continue
        if is_static:
            pipe.infer_one(frames_f32[f_idx], include_io=True)
        else:
            pipe.infer_one(frames_f32[f_idx], tau=0.5, force_stage2=go_s2, include_io=True)
        fin_t = time.perf_counter()
        e2e_lat_ms.append((fin_t - arr_t) * 1000.0)
        processed += 1

    prod_th.join(timeout=2.0)
    wall_s = time.perf_counter() - t_wall0
    drop_pct = dropped / max(1, produced) * 100.0
    ach_fps = processed / max(1e-6, wall_s)
    mean_e2e = float(np.mean(e2e_lat_ms)) if e2e_lat_ms else 0.0
    p99_e2e = float(np.percentile(e2e_lat_ms, 99)) if e2e_lat_ms else 0.0

    return {
        "n_cams": n_cams,
        "target_fps": agg_target_fps,
        "achieved_fps": ach_fps,
        "produced": produced,
        "dropped": dropped,
        "drop_pct": drop_pct,
        "mean_e2e_ms": mean_e2e,
        "p99_e2e_ms": p99_e2e,
    }


# ==============================================================================
# ==============================================================================
def run_dataset_phase5(
    ds_dir: Path,
    cuda: CudaRT,
    args,
    logger: ResultLogger,
):
    manifest = json.loads((ds_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
    ds_tag = manifest["dataset"]
    h_in, w_in = manifest["input_hw"]
    eng_dir = ds_dir / "trt_engines"
    eng_dir.mkdir(parents=True, exist_ok=True)

    logger.log("\n" + "=" * 118)
    logger.log(f"[Jetson Orin Nano Super Phase 5 Benchmark] Dataset={ds_tag} | Static Input=(1, 3, {h_in}, {w_in})")
    logger.log("=" * 118)

    calib_u8 = np.load(ds_dir / manifest["calib_npy"])
    frames_f32 = [
        np.ascontiguousarray(calib_u8[i : i + 1].astype(np.float32) / 255.0)
        for i in range(min(64, len(calib_u8)))
    ]

    ours_m = manifest["ours_m4"]
    cas_m = manifest["cascade_mnv3"]
    r_ok_ours = ours_m["ok_exit_pct"] / 100.0
    r_def_ours = ours_m["def_exit_pct"] / 100.0
    r_ok_cas = cas_m["ok_exit_pct"] / 100.0
    r_def_cas = cas_m["def_exit_pct"] / 100.0

    test_yield = 894.0 / 1004.0 if "ksdd2" in ds_tag else 7396.0 / 10060.0
    test_exit_ours = test_yield * r_ok_ours + (1.0 - test_yield) * r_def_ours
    test_exit_cas = test_yield * r_ok_cas + (1.0 - test_yield) * r_def_cas

    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    logger.log("\n--- Step A: Building / Loading TensorRT Engines ---")
    t_b0 = time.time()

    e_m0_fp32 = build_or_load_engine(ds_dir / "m0_static.onnx", eng_dir / "m0_static_fp32.engine", "fp32", cuda)
    e_m0_fp16 = build_or_load_engine(ds_dir / "m0_static.onnx", eng_dir / "m0_static_fp16.engine", "fp16", cuda)
    e_m4_full_fp16 = build_or_load_engine(ds_dir / "m4_full_static.onnx", eng_dir / "m4_full_fp16.engine", "fp16", cuda)
    e_mnv3_fp16 = build_or_load_engine(ds_dir / "mnv3_stage1.onnx", eng_dir / "mnv3_stage1_fp16.engine", "fp16", cuda)

    e_s1_fp32 = build_or_load_engine(ds_dir / "m4_stage1_gate.onnx", eng_dir / "m4_s1_fp32.engine", "fp32", cuda)
    e_s2_fp32 = build_or_load_engine(ds_dir / "m4_stage2_refine.onnx", eng_dir / "m4_s2_fp32.engine", "fp32", cuda)

    e_s1_fp16 = build_or_load_engine(
        ds_dir / "m4_stage1_gate.onnx", eng_dir / "m4_s1_fp16.engine", "fp16", cuda, fp16_io_names=("f4_enhanced",)
    )
    e_s2_fp16 = build_or_load_engine(
        ds_dir / "m4_stage2_refine.onnx", eng_dir / "m4_s2_fp16.engine", "fp16", cuda, fp16_io_names=("f4_enhanced",)
    )

    e_m0_int8 = e_s1_int8 = e_s2_int8 = None
    if not args.skip_int8:
        try:
            e_m0_int8 = build_or_load_engine(
                ds_dir / "m0_static.onnx", eng_dir / "m0_static_int8.engine", "int8", cuda, calib_samples=calib_u8
            )
            e_s1_int8 = build_or_load_engine(
                ds_dir / "m4_stage1_gate.onnx",
                eng_dir / "m4_s1_int8.engine",
                "int8",
                cuda,
                calib_samples=calib_u8,
                fp16_io_names=("f4_enhanced",),
            )
            s2_int8_path = eng_dir / "m4_s2_int8.engine"
            f4_calib = None
            if not s2_int8_path.exists():
                tmp_pipe = DualZeroCopyPipeline(e_s1_fp16, e_s2_fp16, cuda)
                f4_calib = tmp_pipe.extract_f4_samples(calib_u8)
                tmp_pipe.close()
            e_s2_int8 = build_or_load_engine(
                ds_dir / "m4_stage2_refine.onnx",
                s2_int8_path,
                "int8",
                cuda,
                calib_samples=f4_calib,
                fp16_io_names=("f4_enhanced",),
            )
            logger.log(f"  All FP32 / FP16 / Calibrated-INT8 engines ready in {time.time() - t_b0:.1f}s.")
        except Exception as exc:
            logger.log(f"  [Warn] INT8 engine build skipped due to: {exc}")
            e_m0_int8 = e_s1_int8 = e_s2_int8 = None
    else:
        logger.log(f"  FP32 & FP16 engines ready in {time.time() - t_b0:.1f}s (INT8 skipped by flag).")

    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    logger.log("\n--- Step B: Table D-1 Latency & Throughput Benchmark ---")
    d1_rows = []

    def _run_static_d1(name, prec, engine):
        p = StaticSinglePipeline(engine, cuda)
        try:
            m = benchmark_static_latency(p, frames_f32, warmup=args.warmup, iters=args.iters)
            row = {
                "method": name,
                "prec": prec,
                "s1_ms": m["s1_ms"],
                "s2_ms": 0.0,
                "worst_ms": m["worst_ms"],
                "exp_test_ms": m["worst_ms"],
                "exp_95_ms": m["worst_ms"],
                "p99_95_ms": m["p99_ms"],
                "fps_test": m["fps_worst"],
                "fps_95": m["fps_worst"],
            }
            d1_rows.append(row)
            return row
        finally:
            p.close()

    def _run_dyn_d1(name, prec, pipe, r_ok, r_def, t_exit):
        m = benchmark_dynamic_latency(pipe, frames_f32, r_ok, r_def, t_exit, warmup=args.warmup, iters=args.iters)
        row = {"method": name, "prec": prec, **m}
        d1_rows.append(row)
        return row

    _run_static_d1("M0_Static", "FP32", e_m0_fp32)
    _run_static_d1("M0_Static", "FP16", e_m0_fp16)
    if e_m0_int8 is not None:
        _run_static_d1("M0_Static", "INT8", e_m0_int8)

    _run_static_d1("M4_Full_Single", "FP16", e_m4_full_fp16)

    pipe_cas_fp16 = IndependentCascadePipeline(e_mnv3_fp16, e_m0_fp16, cuda)
    _run_dyn_d1("Cascade_MNv3+26n", "FP16", pipe_cas_fp16, r_ok_cas, r_def_cas, test_exit_cas)

    pipe_ours_fp32 = DualZeroCopyPipeline(e_s1_fp32, e_s2_fp32, cuda)
    _run_dyn_d1("Ours_DualZC", "FP32", pipe_ours_fp32, r_ok_ours, r_def_ours, test_exit_ours)
    pipe_ours_fp32.close()

    pipe_ours_fp16 = DualZeroCopyPipeline(e_s1_fp16, e_s2_fp16, cuda)
    logger.log(
        f"  [Zero-Copy Verify] Ours FP16 Shared Tensor f4_enhanced = "
        f"{pipe_ours_fp16.f4_nbytes/1024.0:.1f} KB ({pipe_ours_fp16.f4_dtype}), shared GPU ptr verified."
    )
    _run_dyn_d1("Ours_DualZC", "FP16", pipe_ours_fp16, r_ok_ours, r_def_ours, test_exit_ours)

    pipe_ours_int8 = None
    if e_s1_int8 is not None and e_s2_int8 is not None:
        pipe_ours_int8 = DualZeroCopyPipeline(e_s1_int8, e_s2_int8, cuda)
        _run_dyn_d1("Ours_DualZC", "INT8", pipe_ours_int8, r_ok_ours, r_def_ours, test_exit_ours)
        pipe_ours_int8.close()

    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    logger.log(f"\n--- Step C: Table D-2 Yield Sweep Power & Thermal ({args.power_sec}s per point) ---")
    d2_rows = []

    pipe_m0_fp16 = StaticSinglePipeline(e_m0_fp16, cuda)
    d2_rows.append(benchmark_sustained_power("M0_Static(FP16,Any)", pipe_m0_fp16, frames_f32, 0.0, args.power_sec, is_static=True))

    exit95_cas = 0.95 * r_ok_cas + 0.05 * r_def_cas
    d2_rows.append(benchmark_sustained_power("Cascade(FP16,rho=95%)", pipe_cas_fp16, frames_f32, exit95_cas, args.power_sec, is_static=False))

    for rho in (0.00, 0.50, 0.80, 0.90, 0.95, 0.98, 0.99):
        ex_rate = rho * r_ok_ours + (1.0 - rho) * r_def_ours
        r_pw = benchmark_sustained_power(
            f"Ours(FP16,rho={rho*100:4.0f}%)", pipe_ours_fp16, frames_f32, ex_rate, args.power_sec, is_static=False
        )
        d2_rows.append(r_pw)
        logger.log(
            f"  {r_pw['label']:<22} | Exit={r_pw['actual_exit_pct']:5.1f}% | "
            f"FPS={r_pw['fps']:6.1f} | VDD_IN={r_pw['vdd_in_w']:5.2f}W | "
            f"FPS/W={r_pw['fps_per_w']:6.2f} | GPU={r_pw['gpu_c_max']:4.1f}C"
        )

    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    logger.log(
        f"\n--- Step D: Table D-3 Multi-Camera Concurrency Stress Test "
        f"({args.cam_fps:.0f} FPS/cam, 95% yield, {args.cam_sec}s each) ---"
    )
    d3_rows = []
    exit95_ours = 0.95 * r_ok_ours + 0.05 * r_def_ours

    for n_cams in (2, 4, 6, 8):
        for m_name, m_pipe, m_exit, m_static in (
            ("M0_Static_FP16", pipe_m0_fp16, 0.0, True),
            ("Cascade_MNv3_FP16", pipe_cas_fp16, exit95_cas, False),
            ("Ours_DualZC_FP16", pipe_ours_fp16, exit95_ours, False),
        ):
            r_mc = benchmark_multicam_concurrency(
                m_pipe,
                frames_f32,
                n_cams=n_cams,
                fps_per_cam=args.cam_fps,
                exit_rate_95=m_exit,
                duration_sec=args.cam_sec,
                is_static=m_static,
            )
            r_mc["method"] = m_name
            d3_rows.append(r_mc)
            logger.log(
                f"  {n_cams} Cams ({r_mc['target_fps']:5.0f} FPS) | {m_name:<18} | "
                f"AchFPS={r_mc['achieved_fps']:6.1f} | Drop={r_mc['drop_pct']:5.2f}% | "
                f"MeanE2E={r_mc['mean_e2e_ms']:5.2f}ms | P99={r_mc['p99_e2e_ms']:5.2f}ms"
            )

    pipe_m0_fp16.close()
    pipe_cas_fp16.close()
    pipe_ours_fp16.close()

    # --------------------------------------------------------------------------
    # --------------------------------------------------------------------------
    lines = [
        "",
        "=" * 118,
        f"[PAPER TABLE D-1] Jetson Orin Nano Super Latency & Quantization on {ds_tag} (Input={h_in}x{w_in})",
        "=" * 118,
        f"{'Method':<18} | {'Prec':>4} | {'S1(ms)':>7} | {'S2(ms)':>7} | {'Worst':>7} | "
        f"{'ExpTst':>7} | {'Exp95%':>7} | {'P99@95':>7} | {'FPS_Tst':>7} | {'FPS_95%':>7}",
        "-" * 118,
    ]
    for r in d1_rows:
        lines.append(
            f"{r['method']:<18} | {r['prec']:>4} | {r['s1_ms']:7.2f} | {r['s2_ms']:7.2f} | {r['worst_ms']:7.2f} | "
            f"{r['exp_test_ms']:7.2f} | {r['exp_95_ms']:7.2f} | {r['p99_95_ms']:7.2f} | "
            f"{r['fps_test']:7.1f} | {r['fps_95']:7.1f}"
        )

    lines.extend([
        "",
        "=" * 118,
        f"[PAPER TABLE D-2] Jetson Yield Sweep Power, Energy Efficiency & Thermal on {ds_tag} ({args.power_sec}s/pt)",
        "=" * 118,
        f"{'Operating Point':<24} | {'Exit%':>6} | {'Avg(ms)':>7} | {'FPS':>7} | "
        f"{'VDD_IN':>7} | {'GPU_CV':>7} | {'FPS/W':>7} | {'GR3D%':>6} | {'GPU_C':>6} | {'Tj_C':>6}",
        "-" * 118,
    ])
    for r in d2_rows:
        vin = f"{r['vdd_in_w']:6.2f}W" if r["vdd_in_w"] > 0 else "   N/A "
        vgpu = f"{r['vdd_gpu_w']:6.2f}W" if r["vdd_gpu_w"] > 0 else "   N/A "
        fpw = f"{r['fps_per_w']:7.2f}" if r["fps_per_w"] > 0 else "    N/A"
        gr3d = f"{r['gr3d_pct']:5.1f}%" if r["gr3d_pct"] >= 0 else "   N/A"
        gc_s = f"{r['gpu_c_max']:5.1f}C" if r["gpu_c_max"] > 0 else "   N/A"
        tj_s = f"{r['tj_c_max']:5.1f}C" if r["tj_c_max"] > 0 else "   N/A"
        lines.append(
            f"{r['label']:<24} | {r['actual_exit_pct']:5.1f}% | {r['avg_ms']:7.2f} | {r['fps']:7.1f} | "
            f"{vin} | {vgpu} | {fpw} | {gr3d} | {gc_s} | {tj_s}"
        )

    lines.extend([
        "",
        "=" * 118,
        f"[PAPER TABLE D-3] Jetson Multi-Camera Concurrency on {ds_tag} ({args.cam_fps:.0f} FPS/cam, rho=95%)",
        "=" * 118,
        f"{'Cams':>4} | {'TargetFPS':>9} | {'Method':<18} | {'AchFPS':>8} | {'Dropped':>7} | "
        f"{'Drop%':>7} | {'MeanE2E':>8} | {'P99_E2E':>8}",
        "-" * 118,
    ])
    for r in d3_rows:
        lines.append(
            f"{r['n_cams']:4d} | {r['target_fps']:9.1f} | {r['method']:<18} | {r['achieved_fps']:8.1f} | "
            f"{r['dropped']:7d} | {r['drop_pct']:6.2f}% | {r['mean_e2e_ms']:6.2f}ms | {r['p99_e2e_ms']:6.2f}ms"
        )
    lines.append("=" * 118 + "\n")

    block = "\n".join(lines)
    logger.log(block)
    (ds_dir / "table_D_results.txt").write_text(block, encoding="utf-8")
    (ds_dir / "table_D_results.json").write_text(
        json.dumps({"d1": d1_rows, "d2": d2_rows, "d3": d3_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return block


def main():
    parser = argparse.ArgumentParser(description="Jetson Orin Nano Super Phase 5 Benchmark")
    parser.add_argument("--pkg-dir", type=str, default=str(Path(__file__).resolve().parent), help="Path to jetson_deploy_pkg directory")
    parser.add_argument("--warmup", type=int, default=60, help="Number of warmup frames for micro-benchmark")
    parser.add_argument("--iters", type=int, default=400, help="Number of timed iterations for micro-benchmark")
    parser.add_argument("--power-sec", type=float, default=20.0, help="Duration (seconds) per yield-sweep power point")
    parser.add_argument("--cam-fps", type=float, default=60.0, help="Per-camera frame rate (FPS) for concurrency test")
    parser.add_argument("--cam-sec", type=float, default=8.0, help="Duration (seconds) per multi-camera concurrency setting")
    parser.add_argument("--skip-int8", action="store_true", help="Skip INT8 calibration and benchmarking")
    args = parser.parse_args()

    pkg_dir = Path(args.pkg_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = pkg_dir / f"jetson_phase5_log_{ts}.txt"
    logger = ResultLogger(log_path)

    try:
        logger.log(f"Benchmark Time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.log(f"TensorRT       : {trt.__version__} | Python {sys.version.split()[0]}")
        logger.log(f"Package Dir    : {pkg_dir}")

        cuda = CudaRT()
        all_blocks = []
        for ds_name in ("ksdd2_ee", "severstal_ee"):
            ds_dir = pkg_dir / ds_name
            if not (ds_dir / "deploy_manifest.json").exists():
                logger.log(f"[Skip] Manifest not found: {ds_dir / 'deploy_manifest.json'}")
                continue
            blk = run_dataset_phase5(ds_dir, cuda, args, logger)
            all_blocks.append(blk)

        summary_path = pkg_dir / "jetson_table_D_summary.txt"
        summary_path.write_text("\n".join(all_blocks), encoding="utf-8")
        logger.log(f"\n[Saved] Table D dual-dataset summary saved to: {summary_path}")
    finally:
        logger.close()
        print(f"\n[Done] Jetson benchmark complete. Log saved to: {log_path}")


if __name__ == "__main__":
    main()
