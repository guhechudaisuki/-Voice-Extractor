"""Process-local reusable inference engines; never cache reference profiles here."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
import logging
import math
import os
import re
import threading

LOGGER = logging.getLogger(__name__)


def _positive_env_float(name):
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def cuda_vram_gb(device='cuda') -> float:
    """Total VRAM for a CUDA device or ONNX provider, in GiB."""
    if device is None or 'cuda' not in str(device).lower():
        return 0.0
    override = _positive_env_float('VOICE_EXTRACT_VRAM_GB')
    if override is not None:
        return override
    try:
        import torch
    except ImportError:
        return 0.0
    try:
        if not torch.cuda.is_available():
            return 0.0
        if isinstance(device, str):
            match = re.fullmatch(r'cuda:(\d+)', device.strip().lower())
            index = int(match[1]) if match else torch.cuda.current_device()
        elif isinstance(device, torch.device) and device.type == 'cuda' and device.index is not None:
            index = device.index
        else:
            index = torch.cuda.current_device()
        return float(torch.cuda.get_device_properties(index).total_memory) / (1024.0 ** 3)
    except Exception:
        return 0.0


def cuda_free_vram_gb(device='cuda') -> float | None:
    """Free device memory across runtimes, unavailable for simulated VRAM tiers."""
    if os.environ.get('VOICE_EXTRACT_VRAM_GB') is not None:
        return None
    match = re.fullmatch(r'cuda(?::(\d+)|executionprovider)?', str(device).strip().lower())
    if match is None:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        index = int(match[1]) if match[1] is not None else torch.cuda.current_device()
        free, _ = torch.cuda.mem_get_info(index)
        return float(free) / (1024.0 ** 3)
    except ImportError:
        return None
    except Exception as error:
        LOGGER.debug('无法读取 %s 空闲显存：%s', device, error)
        return None


def adaptive_batch_size(device, base, *, tier_8gb=None, tier_16gb=None, tier_24gb=None) -> int:
    """Select a batch limit with headroom for cards reporting slightly less VRAM."""
    base = max(1, int(base))
    vram_gb = cuda_vram_gb(device)
    if vram_gb < 7.0:
        selected = base
    elif vram_gb < 14.0:
        selected = base * 2 if tier_8gb is None else int(tier_8gb)
    elif vram_gb < 22.0:
        selected = base * 3 if tier_16gb is None else int(tier_16gb)
    else:
        selected = base * 4 if tier_24gb is None else int(tier_24gb)
    scale = _positive_env_float('VOICE_EXTRACT_BATCH_SCALE')
    if scale is not None:
        selected = round(selected * min(4.0, max(0.25, scale)))
    return max(1, int(selected))


def batch_size_for_length(limit, length, budget):
    """Cap a batch by its total frames or samples, keeping a single item runnable."""
    return limit if budget is None else min(limit, max(1, budget // max(1, length)))


def reduced_batch_budget(previous, step, length):
    budget = step * max(1, length)
    return budget if previous is None else min(previous, budget)


def resource_key(name, *paths):
    """Invalidate universal weights when an atomic model update replaces them."""
    records = []
    skip_suffixes = {'.previous', '.bak', '.tmp', '.lock', '.md', '.png', '.jpg', '.wav'}
    skip_names = {'replay_bank.pt', 'global_rollback.json', 'reinforcement_meta.json'}
    for value in paths:
        path = Path(value)
        if path.is_dir():
            for p in sorted(path.rglob('*')):
                if not p.is_file():
                    continue
                if p.name in skip_names or p.suffix.lower() in skip_suffixes or 'example' in p.parts:
                    continue
                st = p.stat()
                records.append((str(p.resolve()), st.st_size, st.st_mtime_ns))
        elif path.exists():
            stat = path.stat()
            records.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
        else:
            records.append((str(path.resolve()), None, None))
    return name, tuple(records)


def is_memory_error(error):
    if isinstance(error, MemoryError) or type(error).__name__ == 'OutOfMemoryError':
        return True
    message = str(error).lower()
    if re.search(r'\b(?:cuda failure 2|oom)\b', message):
        return True
    return any(term in message for term in
               ('out of memory', 'cuda_error_out_of_memory', 'cublas_status_alloc_failed',
                'failed to allocate memory', 'cudnn_status_alloc_failed',
                'cudaerrormemoryallocation',
                'smaller than requested bytes', 'bfcarena::allocaterawinternal'))


def is_cuda_runtime_error(error) -> bool:
    if is_memory_error(error):
        return False
    error_type = f'{type(error).__module__}.{type(error).__name__}'
    message = f'{error_type}: {error}'.lower()
    return any(term in message for term in (
        'cudnn_status_', 'cudnn failure', 'cudnn error', 'cudnnconvolution',
        'cublas_status_', 'cublas failed', 'cuda error', 'cuda failure', 'cuda failed',
        'cuda_error_', 'cudaexecutionprovider', 'providers\\cuda', 'providers/cuda',
        'no kernel image is available', 'not compatible with the current pytorch',
        'invalid device function', 'illegal memory access', 'illegal instruction',
        'nvrtc', 'curand', 'cusolver', 'cufft',
    )) or any(term in error_type.lower() for term in ('cudaerror', 'cudnnerror', 'cudafailure', 'cudnnfailure'))


def is_ort_fallback_error(error) -> bool:
    return not is_memory_error(error) and (
        isinstance(error, RuntimeError) or type(error).__module__.startswith('onnxruntime')
        or is_cuda_runtime_error(error)
    )


def onnx_primary_provider(session) -> str:
    providers = session.get_providers()
    if not providers:
        return ''
    provider = providers[0]
    return provider[0] if isinstance(provider, tuple) else provider


def _switch_onnx_provider(value, device):
    session = value.session
    providers = ['CPUExecutionProvider']
    if device == 'cuda':
        providers.insert(0, 'CUDAExecutionProvider')
        cuda_opts = getattr(value, '_cuda_provider_options',
                            {'cudnn_conv_algo_search': 'HEURISTIC', 'arena_extend_strategy': 'kSameAsRequested'})
        try:
            session.set_providers(providers, [cuda_opts, {}])
        except TypeError:
            session.set_providers(providers)
    else:
        session.set_providers(providers)
    actual = onnx_primary_provider(session)
    if not actual:
        raise RuntimeError(f'{type(value).__name__} 切换至 {providers[0]} 后 ORT 会话没有可用的执行器')
    return actual


def cuda_with_fp32_retry(infer, *, disable_cudnn, label, logger):
    """Return the checked result and whether future GPU calls should bypass cuDNN."""
    import torch

    if not disable_cudnn:
        try:
            return infer(False), False
        except RuntimeError as error:
            if is_memory_error(error):
                raise
            reason = str(error)
    with torch.autocast('cuda', enabled=False), torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
        result = infer(True)
    if not disable_cudnn:
        logger.warning('%s CUDA 推理异常，已改用 GPU FP32 并禁用 cuDNN：%s', label, reason)
    return result, True


class ModelPool:
    """Serialized leases protect inference from concurrent LRU device migration.

    Only role-independent engines belong in this pool. Stateful wrappers such
    as DualSpeakerVerifier and ClusterAnalyzer are always created per task.
    Torch engines can move to CPU RAM without deserializing their weights.
    Other runtimes may implement ``to_device`` (e.g. CTranslate2 unload/load).
    """
    def __init__(self, max_gpu_models=None):
        self.max_gpu_models = max_gpu_models
        self._models = OrderedDict()
        self._lock = threading.RLock()
        self._active = set()
        self._cpu_pinned = set()
        self.loads = {}

    @property
    def max_gpu_models(self):
        if self._max_gpu_models is not None:
            return self._max_gpu_models
        override = os.environ.get('VOICE_EXTRACT_GPU_MODEL_LIMIT')
        if override is not None:
            return int(override)
        # Keep CUDA discovery out of the frozen launcher's import path.
        vram = cuda_vram_gb('cuda')
        if 0 < vram < 7.0:
            return 3
        if 7.0 <= vram < 14.0:
            return 5
        return 10

    @max_gpu_models.setter
    def max_gpu_models(self, value):
        self._max_gpu_models = None if value is None else int(value)

    def get(self, key, factory, *, device='cpu'):
        with self._lock:
            if key not in self._models:
                if device == 'cuda':
                    self._make_room()
                value = factory()
                # Engines that evict peers on OOM must also exclude themselves outside a lease.
                if hasattr(value, '_pool_key'):
                    value._pool_key = key
                self._models[key] = value
                if getattr(value, '_initialized_after_oom', False):
                    self._cpu_pinned.add(key)
                self.loads[key] = self.loads.get(key, 0) + 1
            return _PooledEngine(self, key, device)

    @staticmethod
    def _on_gpu(value):
        return str(getattr(value, 'device', 'cpu')).lower().startswith('cuda')

    @staticmethod
    def _release_cuda_cache():
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _halve_cuda_batch(size, label):
        ModelPool._release_cuda_cache()
        step = max(1, size // 2)
        LOGGER.warning('%s 显存不足，批大小从 %d 降至 %d 重试', label, size, step)
        return step

    @staticmethod
    def _move(value, device):
        import torch
        if hasattr(value, 'to_device'):
            moved = value.to_device(device) is not False
            if moved and device == 'cpu':
                ModelPool._release_cuda_cache()
            return moved
        model = getattr(value, 'model', None)
        if isinstance(model, torch.nn.Module):
            # CPU kernels may not support half; restore the preferred GPU dtype
            # when bringing the same weights back into VRAM.
            if not hasattr(value, '_pool_gpu_dtype'):
                value._pool_gpu_dtype = next(model.parameters()).dtype
            model.to(device=device, dtype=(value._pool_gpu_dtype if device == 'cuda'
                                          else torch.float32))
            old = getattr(value, 'device', 'cpu')
            value.device = torch.device(device) if isinstance(old, torch.device) else device
            if device == 'cpu':
                ModelPool._release_cuda_cache()
            return True
        session = getattr(value, 'session', None)
        if session is not None and hasattr(session, 'set_providers'):
            try:
                actual = _switch_onnx_provider(value, device)
            except Exception as error:
                if device != 'cpu' or not hasattr(value, 'cpu_fallback'):
                    raise
                LOGGER.warning('%s 切换至 CPU 失败，重新创建会话：%s', type(value).__name__, error)
                value.cpu_fallback()
                ModelPool._release_cuda_cache()
                return True
            value.device = (actual if 'ExecutionProvider' in str(getattr(value, 'device', ''))
                            else 'cuda' if actual == 'CUDAExecutionProvider' else 'cpu')
            if device == 'cuda' and actual != 'CUDAExecutionProvider':
                value._force_cpu_fallback = True
                LOGGER.warning('%s 请求切换至 CUDA，但 ORT 实际使用 %s，永久切换至 CPU',
                               type(value).__name__, actual)
            if device == 'cpu':
                ModelPool._release_cuda_cache()
            return True
        return False

    def _evict_to_cpu(self, key, value):
        if not self._move(value, 'cpu'):
            return False
        if getattr(value, '_oom_during_evict', False):
            value._oom_during_evict = False
            if not getattr(value, '_force_cpu_fallback', False):
                self._cpu_pinned.add(key)
        return True

    def _make_room(self, exclude=None):
        resident = sum(self._on_gpu(v) for v in self._models.values())
        limit = self.max_gpu_models
        moved_any = False
        for key, value in self._models.items():
            if resident < limit:
                break
            if key != exclude and key not in self._active and self._on_gpu(value):
                if self._evict_to_cpu(key, value):
                    resident -= 1
                    moved_any = True
        if moved_any:
            self._release_cuda_cache()

    def evict_all_gpu(self, exclude=None):
        """Offload idle models, release external GPU memory and clear the CUDA cache."""
        self._evict_idle_models(exclude, keep_types=(), release_external=True)

    def evict_idle_except(self, *, exclude=None, keep_types=()) -> bool:
        """Offload only idle CUDA engines other than the requested model types."""
        return self._evict_idle_models(exclude, keep_types=keep_types, release_external=False)

    def _evict_idle_models(self, exclude, *, keep_types, release_external):
        with self._lock:
            moved_any = False
            for key, value in list(self._models.items()):
                if key == exclude or key in self._active or isinstance(value, keep_types):
                    continue
                if self._on_gpu(value):
                    try:
                        if self._evict_to_cpu(key, value):
                            moved_any = True
                    except Exception as error:
                        LOGGER.warning('%s GPU 驱逐失败：%s', type(value).__name__, error)
                        if is_cuda_runtime_error(error):
                            value._force_cpu_fallback = True
                            if hasattr(value, 'cpu_fallback'):
                                value.cpu_fallback()
                                moved_any = True
                if not release_external:
                    continue
                try:
                    release_vram = getattr(value, 'release_vram', None)
                    if callable(release_vram) and release_vram():
                        moved_any = True
                except Exception as error:
                    LOGGER.warning('%s 释放显存失败：%s', type(value).__name__, error)
            if moved_any:
                import gc
                gc.collect()
            if moved_any or release_external:
                self._release_cuda_cache()
            return moved_any

    def _fallback_to_cpu(self, key, value, *, permanent, reason):
        if hasattr(value, 'cpu_fallback'):
            value.cpu_fallback()
        elif not self._move(value, 'cpu'):
            raise RuntimeError(f'{type(value).__name__} does not support CPU fallback: {reason}')
        if permanent:
            value._force_cpu_fallback = True
            LOGGER.warning('%s CUDA 运行时异常，永久切换至 CPU：%s', type(value).__name__, reason)
        else:
            self._cpu_pinned.add(key)
            LOGGER.warning('%s GPU 显存不足，临时切换至 CPU：%s', type(value).__name__, reason)
        self._release_cuda_cache()

    @contextmanager
    def lease(self, key, device):
        with self._lock:
            value = self._models[key]
            pinned = key in self._cpu_pinned or getattr(value, '_force_cpu_fallback', False)
            effective_device = 'cpu' if pinned else device
            if effective_device == 'cuda' and not self._on_gpu(value):
                self._make_room(exclude=key)
                for attempt in range(2):
                    if attempt:
                        self.evict_all_gpu(exclude=key)
                    try:
                        self._move(value, effective_device)
                        break
                    except Exception as error:
                        permanent = is_cuda_runtime_error(error)
                        if not permanent and not is_memory_error(error):
                            raise
                        if not permanent and not attempt:
                            continue
                        reason = str(error)
                    self._fallback_to_cpu(key, value, permanent=permanent, reason=reason)
                    break
            elif effective_device == 'cpu' and self._on_gpu(value):
                if hasattr(value, 'cpu_fallback'):
                    value.cpu_fallback()
                    self._release_cuda_cache()
                else:
                    self._move(value, 'cpu')
            elif (effective_device == 'cpu' and getattr(value, 'device', None) in {'parked', 'unloaded'}
                  and hasattr(value, 'cpu_fallback')):
                value.cpu_fallback()
            self._models.move_to_end(key)
            self._active.add(key)
            was_gpu = self._on_gpu(value)
            try:
                yield value
            finally:
                if (was_gpu and str(value.device).lower().startswith('cpu')
                        and not getattr(value, '_force_cpu_fallback', False)):
                    self._cpu_pinned.add(key)
                self._active.discard(key)

    def clear_task_state(self):
        """Release episode embeddings and forget temporary OOM limits."""
        with self._lock:
            self._cpu_pinned.clear()
            for value in self._models.values():
                cache = getattr(value, 'feature_cache', None)
                if cache is not None:
                    cache.memory.clear()
                for target in (value, getattr(value, 'model', None)):
                    for attr in ('_oom_batch_cap', '_oom_budget_samples', '_oom_sample_budget',
                                 '_oom_frame_budget', '_uvr_batch_size', '_roformer_batch_size'):
                        if hasattr(target, attr):
                            setattr(target, attr, None)
                if hasattr(value, '_oom_batch_reduced'):
                    if value._oom_batch_reduced and hasattr(value, '_default_batch_size'):
                        value.batch_size = value._default_batch_size()
                    value._oom_batch_reduced = False

    def clear(self):
        with self._lock:
            self._cpu_pinned.clear()
            for value in self._models.values():
                close = getattr(value, 'close', None)
                if close is not None:
                    close()
            self._models.clear()
            self._release_cuda_cache()


class _PooledEngine:
    def __init__(self, pool, key, device):
        object.__setattr__(self, '_pool', pool)
        object.__setattr__(self, '_key', key)
        object.__setattr__(self, '_device', device)

    def __getattr__(self, name):
        with self._pool._lock:
            value = getattr(self._pool._models[self._key], name)
        if not callable(value):
            return value
        def invoke(*args, _defer_oom=False, **kwargs):
            with self._pool.lease(self._key, self._device) as engine:
                try:
                    return getattr(engine, name)(*args, **kwargs)
                except Exception as error:
                    if not self._pool._on_gpu(engine):
                        raise
                    permanent = is_cuda_runtime_error(error)
                    # An outer batch loop can retry smaller inputs on this same GPU.
                    if not permanent and (_defer_oom or not is_memory_error(error)):
                        raise
                    reason = f'{name}: {error}'
                self._pool._fallback_to_cpu(self._key, engine, permanent=permanent, reason=reason)
                return getattr(engine, name)(*args, **kwargs)
        return invoke

    def __setattr__(self, name, value):
        with self._pool._lock:
            setattr(self._pool._models[self._key], name, value)

    def close(self):
        # The owning pool, rather than one episode, controls model lifetime.
        pass

    def __call__(self, *args, **kwargs):
        return self.__getattr__('__call__')(*args, **kwargs)


def effective_device(engine):
    """Device the next lease will request, including CPU fallback and task pinning."""
    if isinstance(engine, _PooledEngine):
        with engine._pool._lock:
            raw = engine._pool._models[engine._key]
            if engine._key in engine._pool._cpu_pinned or getattr(raw, '_force_cpu_fallback', False):
                return 'cpu'
            return engine._device
    return 'cpu' if getattr(engine, '_force_cpu_fallback', False) else getattr(engine, 'device', 'cpu')


MODEL_POOL = ModelPool()


def run_single_torch_cpu(model, device, label, infer, *, owner=None):
    """Retry one oversized input in FP32, restoring residency before lease exit."""
    import torch

    gpu_dtype = getattr(owner, '_pool_gpu_dtype', None)
    if gpu_dtype is None:
        parameter = next(model.parameters(), None) if hasattr(model, 'parameters') else None
        gpu_dtype = parameter.dtype if parameter is not None else getattr(model, 'dtype', torch.float32)
        if owner is not None:
            owner._pool_gpu_dtype = gpu_dtype
    cpu = torch.device('cpu')
    LOGGER.warning('%s 单条输入超出显存，仅此条改用 FP32 CPU', label)
    model.to('cpu', dtype=torch.float32)
    if owner is not None:
        owner.device = cpu
    ModelPool._release_cuda_cache()
    try:
        result = infer(cpu)
    finally:
        ModelPool._release_cuda_cache()
        try:
            model.to(device, dtype=gpu_dtype)
        except Exception as error:
            # Module.to may have moved only a prefix of the parameters.
            model.to('cpu', dtype=torch.float32)
            ModelPool._release_cuda_cache()
            if not is_memory_error(error):
                raise
            LOGGER.warning('%s 恢复 GPU 驻留时显存不足，本集继续使用 CPU：%s', label, error)
            device = cpu
        if owner is not None:
            owner.device = device
    return result, device


def run_single_onnx_cpu(owner, infer):
    """Temporarily switch providers for one window without pinning a healthy session."""
    label = type(owner).__name__
    LOGGER.warning('%s 单条输入超出显存，仅此条改用 CPU', label)
    ModelPool._release_cuda_cache()
    if not ModelPool._move(owner, 'cpu'):
        raise RuntimeError(f'{label} 无法切换至 CPU 执行单条推理')
    try:
        return infer()
    finally:
        ModelPool._release_cuda_cache()
        try:
            ModelPool._move(owner, 'cuda')
        except Exception as error:
            # ORT destroys the old session before building the new one.
            owner.cpu_fallback()
            if is_memory_error(error):
                LOGGER.warning('%s 恢复 CUDA 会话时显存不足，本集继续使用 CPU：%s', label, error)
            elif is_ort_fallback_error(error):
                owner._force_cpu_fallback = True
                LOGGER.warning('%s 恢复 CUDA 会话异常，永久切换至 CPU：%s', label, error)
            else:
                raise


def pooled_encoder(factory, device, *weights, **kwargs):
    key = resource_key(getattr(factory, '__name__', type(factory).__qualname__), *weights)
    def create():
        for attempt in range(2):
            if attempt:
                MODEL_POOL.evict_all_gpu()
            try:
                return factory(device=device, **kwargs)
            except Exception as error:
                if device != 'cuda':
                    raise
                permanent = is_cuda_runtime_error(error)
                if not permanent and not is_memory_error(error):
                    raise
                if permanent:
                    LOGGER.warning('%s CUDA 初始化异常，永久切换至 CPU：%s', key[0], error)
                    break
        instance = factory(device='cpu', **kwargs)
        if permanent:
            instance._force_cpu_fallback = True
        else:
            instance._initialized_after_oom = True
        return instance
    return MODEL_POOL.get((key, device, factory), create, device=device)
