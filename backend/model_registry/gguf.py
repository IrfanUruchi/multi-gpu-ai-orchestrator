from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO


class GGUFError(Exception):
    pass


@dataclass(frozen=True)
class GGUFMetadata:
    version: int
    tensor_count: int
    metadata_count: int
    values: dict[str, Any]


# GGUF metadata value types.
UINT8 = 0
INT8 = 1
UINT16 = 2
INT16 = 3
UINT32 = 4
INT32 = 5
FLOAT32 = 6
BOOL = 7
STRING = 8
ARRAY = 9
UINT64 = 10
INT64 = 11
FLOAT64 = 12


_SCALAR_FORMATS: dict[int, str] = {
    UINT8: "<B",
    INT8: "<b",
    UINT16: "<H",
    INT16: "<h",
    UINT32: "<I",
    INT32: "<i",
    FLOAT32: "<f",
    BOOL: "<B",
    UINT64: "<Q",
    INT64: "<q",
    FLOAT64: "<d",
}


_FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    4: "Q4_1_SOME_F16",
    5: "Q4_2",
    6: "Q4_3",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "IQ3_XXS",
    22: "IQ1_S",
    23: "IQ4_NL",
    24: "IQ3_S",
    25: "IQ2_S",
    26: "IQ4_XS",
    27: "I8",
    28: "I16",
    29: "I32",
    30: "I64",
    31: "F64",
    32: "IQ1_M",
    33: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    36: "MXFP4",
}


_CAPTURE_ARRAY_KEYS = {
    "general.tags",
    "general.languages",
    "general.datasets",
    "tokenizer.chat_templates",
}


_MAX_METADATA_COUNT = 100_000
_MAX_STRING_BYTES = 256 * 1024 * 1024
_MAX_CAPTURE_STRING_BYTES = 4 * 1024 * 1024
_MAX_ARRAY_ELEMENTS = 10_000_000
_MAX_CAPTURE_ARRAY_ELEMENTS = 256
_MAX_NESTING_DEPTH = 8


class _Reader:
    def __init__(
        self,
        stream: BinaryIO,
        *,
        file_size: int,
    ) -> None:
        self.stream = stream
        self.file_size = file_size

    def read_exact(
        self,
        length: int,
    ) -> bytes:
        if length < 0:
            raise GGUFError(
                "Negative read length."
            )

        data = self.stream.read(length)

        if len(data) != length:
            raise GGUFError(
                "Unexpected end of GGUF file."
            )

        return data

    def unpack(
        self,
        format_string: str,
    ) -> Any:
        size = struct.calcsize(format_string)

        return struct.unpack(
            format_string,
            self.read_exact(size),
        )[0]

    def read_u32(self) -> int:
        return int(self.unpack("<I"))

    def read_u64(self) -> int:
        return int(self.unpack("<Q"))

    def skip_bytes(
        self,
        length: int,
    ) -> None:
        if length < 0:
            raise GGUFError(
                "Negative skip length."
            )

        target = self.stream.tell() + length

        if target > self.file_size:
            raise GGUFError(
                "GGUF value extends beyond file size."
            )

        self.stream.seek(
            length,
            os.SEEK_CUR,
        )

    def read_string(
        self,
        *,
        capture: bool = True,
        maximum_capture: int = (
            _MAX_CAPTURE_STRING_BYTES
        ),
    ) -> str | None:
        length = self.read_u64()

        if length > _MAX_STRING_BYTES:
            raise GGUFError(
                "GGUF string exceeds safety limit."
            )

        if not capture:
            self.skip_bytes(length)
            return None

        if length > maximum_capture:
            preview = self.read_exact(
                maximum_capture
            )

            self.skip_bytes(
                length - maximum_capture
            )

            return preview.decode(
                "utf-8",
                errors="replace",
            )

        return self.read_exact(
            length
        ).decode(
            "utf-8",
            errors="replace",
        )

    def read_value(
        self,
        value_type: int,
        *,
        capture_array: bool = False,
        depth: int = 0,
    ) -> Any:
        if depth > _MAX_NESTING_DEPTH:
            raise GGUFError(
                "GGUF metadata nesting is too deep."
            )

        if value_type in _SCALAR_FORMATS:
            value = self.unpack(
                _SCALAR_FORMATS[value_type]
            )

            if value_type == BOOL:
                if value not in {0, 1}:
                    raise GGUFError(
                        "Invalid GGUF boolean value."
                    )

                return bool(value)

            return value

        if value_type == STRING:
            return self.read_string()

        if value_type == ARRAY:
            element_type = self.read_u32()
            count = self.read_u64()

            if count > _MAX_ARRAY_ELEMENTS:
                raise GGUFError(
                    "GGUF metadata array exceeds "
                    "safety limit."
                )

            should_capture = (
                capture_array
                and count
                <= _MAX_CAPTURE_ARRAY_ELEMENTS
            )

            if not should_capture:
                self.skip_array(
                    element_type,
                    count,
                    depth=depth + 1,
                )

                return None

            return [
                self.read_value(
                    element_type,
                    capture_array=True,
                    depth=depth + 1,
                )
                for _ in range(count)
            ]

        raise GGUFError(
            f"Unsupported GGUF metadata type: "
            f"{value_type}"
        )

    def skip_value(
        self,
        value_type: int,
        *,
        depth: int,
    ) -> None:
        if depth > _MAX_NESTING_DEPTH:
            raise GGUFError(
                "GGUF metadata nesting is too deep."
            )

        if value_type in _SCALAR_FORMATS:
            self.skip_bytes(
                struct.calcsize(
                    _SCALAR_FORMATS[value_type]
                )
            )

            return

        if value_type == STRING:
            length = self.read_u64()

            if length > _MAX_STRING_BYTES:
                raise GGUFError(
                    "GGUF string exceeds safety limit."
                )

            self.skip_bytes(length)
            return

        if value_type == ARRAY:
            element_type = self.read_u32()
            count = self.read_u64()

            if count > _MAX_ARRAY_ELEMENTS:
                raise GGUFError(
                    "GGUF metadata array exceeds "
                    "safety limit."
                )

            self.skip_array(
                element_type,
                count,
                depth=depth + 1,
            )

            return

        raise GGUFError(
            f"Unsupported GGUF metadata type: "
            f"{value_type}"
        )

    def skip_array(
        self,
        element_type: int,
        count: int,
        *,
        depth: int,
    ) -> None:
        if element_type in _SCALAR_FORMATS:
            self.skip_bytes(
                struct.calcsize(
                    _SCALAR_FORMATS[element_type]
                )
                * count
            )

            return

        for _ in range(count):
            self.skip_value(
                element_type,
                depth=depth,
            )


def read_gguf_metadata(
    path: str | Path,
) -> GGUFMetadata:
    model_path = Path(path)

    try:
        file_size = model_path.stat().st_size
    except OSError as error:
        raise GGUFError(str(error)) from error

    try:
        with model_path.open("rb") as stream:
            reader = _Reader(
                stream,
                file_size=file_size,
            )

            magic = reader.read_exact(4)

            if magic != b"GGUF":
                raise GGUFError(
                    "File does not contain GGUF magic."
                )

            version = reader.read_u32()

            if version not in {2, 3}:
                raise GGUFError(
                    "Unsupported GGUF version: "
                    f"{version}"
                )

            tensor_count = reader.read_u64()
            metadata_count = reader.read_u64()

            if metadata_count > _MAX_METADATA_COUNT:
                raise GGUFError(
                    "GGUF metadata count exceeds "
                    "safety limit."
                )

            values: dict[str, Any] = {}

            for _ in range(metadata_count):
                key = reader.read_string(
                    maximum_capture=65_535
                )

                if key is None:
                    raise GGUFError(
                        "GGUF metadata key is missing."
                    )

                value_type = reader.read_u32()

                value = reader.read_value(
                    value_type,
                    capture_array=(
                        key in _CAPTURE_ARRAY_KEYS
                    ),
                )

                if value is not None:
                    values[key] = value

            return GGUFMetadata(
                version=version,
                tensor_count=tensor_count,
                metadata_count=metadata_count,
                values=values,
            )

    except OSError as error:
        raise GGUFError(str(error)) from error


def quantization_name(
    metadata: dict[str, Any],
    file_name: str,
) -> str | None:
    raw_file_type = metadata.get(
        "general.file_type"
    )

    if isinstance(raw_file_type, int):
        known = _FILE_TYPES.get(
            raw_file_type
        )

        if known:
            return known

        return f"FILE_TYPE_{raw_file_type}"

    upper_name = file_name.upper()

    patterns = (
        r"(IQ\d(?:_[A-Z0-9]+)+)",
        r"(Q\d(?:_[A-Z0-9]+)+)",
        r"(BF16)",
        r"(F16)",
        r"(F32)",
        r"(MXFP4)",
    )

    for pattern in patterns:
        match = re.search(
            pattern,
            upper_name,
        )

        if match:
            return match.group(1)

    return None


def integer_value(
    metadata: dict[str, Any],
    key: str,
) -> int | None:
    value = metadata.get(key)

    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return value

    return None
