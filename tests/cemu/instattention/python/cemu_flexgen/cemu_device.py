from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np
from phase_profiler import profile_client_call, profile_scope, stack_profiler

try:
    from _cemu_client import CemuClient, MemoryRange, ProgramTarget
except ImportError as error:
    raise ImportError(
        "cannot import _cemu_client; build it in the Guest with "
        "'make instattention' and add instattention/build-guest to PYTHONPATH"
    ) from error


@dataclass(frozen=True)
class RangeSpec:
    path: str
    size: int
    offset: int = 0

    def __post_init__(self):
        if not self.path:
            raise ValueError("range path is required")
        if self.size <= 0:
            raise ValueError("range size must be positive")
        if self.offset < 0:
            raise ValueError("range offset cannot be negative")
        if self.offset % 512 != 0 or self.size % 512 != 0:
            raise ValueError("range offset and size must be 512-byte aligned")


class CemuDevice:
    def __init__(
        self,
        program_name: str,
        program_path: str,
        function_name: str,
        ranges: Iterable[RangeSpec],
        control_path: str = "/dev/nvme0c3",
        namespace_path: str = "/dev/ng0n3",
        cuda_target: bool = False,
        program_runtime: int = 0,
        runtime_scale_tenths: int = 0,
        indirect: bool = False,
        replace_existing: bool = False,
        profiler=None,
        profile_range_names=None,
        async_attention=False,
    ):
        if not program_name:
            raise ValueError("program name is required")
        if not program_path:
            raise ValueError("program path is required")
        if not function_name:
            raise ValueError("function name is required")

        range_specs = tuple(ranges)
        if not range_specs:
            raise ValueError("at least one memory range is required")
        if not all(isinstance(spec, RangeSpec) for spec in range_specs):
            raise TypeError("ranges must contain RangeSpec objects")

        normalized_program_path = str(program_path)
        if (
            not Path(normalized_program_path).is_absolute()
            and not normalized_program_path.startswith(".")
        ):
            normalized_program_path = f"./{normalized_program_path}"

        self.program_name = program_name
        self.program_path = normalized_program_path
        self.function_name = function_name
        self.ranges = range_specs
        self.control_path = control_path
        self.namespace_path = namespace_path
        self.cuda_target = cuda_target
        self.program_runtime = program_runtime
        self.runtime_scale_tenths = runtime_scale_tenths
        self.indirect = indirect
        self.replace_existing = replace_existing
        self.profiler = profiler
        self.profile_range_names = dict(profile_range_names or {})
        self._client: Optional[CemuClient] = None
        self.async_attention = bool(async_attention)

    @property
    def is_open(self) -> bool:
        return self._client is not None

    @property
    def program_id(self) -> int:
        return self._require_client().program_id

    @property
    def memory_range_set_id(self) -> int:
        return self._require_client().memory_range_set_id

    @property
    def memory_range_count(self) -> int:
        return self._require_client().memory_range_count

    def open(self):
        if self._client is not None:
            return self

        client = CemuClient(self.control_path, self.namespace_path)
        try:
            target = (
                ProgramTarget.CUDA_DEVICE_POINTER
                if self.cuda_target
                else ProgramTarget.HOST
            )
            client.load_program(
                self.program_name,
                self.program_path,
                self.function_name,
                target,
                self.program_runtime,
                self.runtime_scale_tenths,
                self.indirect,
                self.replace_existing,
            )
            client.activate_program()
            client.create_memory_ranges(
                [MemoryRange(spec.path, spec.offset, spec.size) for spec in self.ranges],
                **({"pinned": True} if self.async_attention else {})
            )
            if self.async_attention:
                client.enable_async_attention()
        except Exception:
            client.close()
            raise

        self._client = client
        return self

    def write_tensor(
        self,
        range_index: int,
        value: Any,
        range_offset: int = 0,
    ) -> None:
        spec = self._range_spec(range_index)
        array = self._to_numpy(value)
        self._validate_transfer(spec, array.nbytes, range_offset)
        name = "attention." + self.profile_range_names.get(range_index, f"mr{range_index}") + ".write"
        profile_client_call(self.profiler, name, self._require_client().write_range,
                            range_index, array, range_offset)

    def read_tensor(
        self,
        range_index: int,
        shape: Sequence[int],
        dtype: Any,
        range_offset: int = 0,
    ) -> np.ndarray:
        spec = self._range_spec(range_index)
        normalized_shape = self._normalize_shape(shape)
        normalized_dtype = np.dtype(dtype)
        element_count = int(np.prod(normalized_shape, dtype=np.int64))
        size = element_count * normalized_dtype.itemsize
        self._validate_transfer(spec, size, range_offset)

        name = "attention." + self.profile_range_names.get(range_index, f"mr{range_index}") + ".read"
        raw = profile_client_call(self.profiler, name, self._require_client().read_range,
                                  range_index, size, range_offset)
        with profile_scope(stack_profiler(self.profiler), name + ".unpack_wall", size):
            return np.asarray(raw).view(normalized_dtype).reshape(normalized_shape).copy()

    def read_tensor_into(self, range_index: int, output: np.ndarray,
                         range_offset: int = 0) -> np.ndarray:
        if (not isinstance(output, np.ndarray) or not output.flags.c_contiguous or
                not output.flags.writeable or output.dtype.hasobject):
            raise ValueError("output must be a writable C-contiguous numeric array")
        self._validate_transfer(self._range_spec(range_index), output.nbytes, range_offset)
        name = "attention." + self.profile_range_names.get(range_index, f"mr{range_index}") + ".read"
        profile_client_call(self.profiler, name, self._require_client().read_range_into,
                            range_index, output, range_offset)
        return output

    def execute(
        self,
        cparam1: int = 0,
        cparam2: int = 0,
        group: int = 0,
        chunk_nlb: int = 0,
        runtime: int = 0,
        metadata: Any = None,
    ) -> int:
        if metadata is not None and not isinstance(
            metadata, (bytes, bytearray, memoryview, np.ndarray)
        ):
            metadata = self._to_numpy(metadata)

        return profile_client_call(self.profiler, "attention.execute", self._require_client().execute,
            cparam1,
            cparam2,
            group,
            chunk_nlb,
            runtime,
            metadata,
        )

    def close(self) -> None:
        if self._client is None:
            return
        self._client.close()
        self._client = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _require_client(self) -> CemuClient:
        if self._client is None:
            raise RuntimeError("CEMU device is not open")
        return self._client

    def _range_spec(self, range_index: int) -> RangeSpec:
        if not isinstance(range_index, int):
            raise TypeError("range index must be an integer")
        if range_index < 0 or range_index >= len(self.ranges):
            raise IndexError("invalid CEMU memory range index")
        return self.ranges[range_index]

    @staticmethod
    def _validate_transfer(spec: RangeSpec, size: int, range_offset: int) -> None:
        if range_offset < 0 or range_offset % 512 != 0:
            raise ValueError("range offset must be a non-negative multiple of 512")
        if size < 0 or range_offset + size > spec.size:
            raise ValueError("tensor exceeds the configured CEMU memory range")

        aligned_size = (size + 511) // 512 * 512
        if range_offset + aligned_size > spec.size:
            raise ValueError("aligned tensor transfer exceeds the CEMU memory range")

    @staticmethod
    def _normalize_shape(shape: Sequence[int]) -> Tuple[int, ...]:
        normalized = tuple(int(dimension) for dimension in shape)
        if any(dimension < 0 for dimension in normalized):
            raise ValueError("tensor dimensions cannot be negative")
        return normalized

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return np.ascontiguousarray(value)

        if hasattr(value, "detach"):
            value = value.detach().contiguous().cpu().numpy()
            return np.ascontiguousarray(value)

        return np.ascontiguousarray(value)
