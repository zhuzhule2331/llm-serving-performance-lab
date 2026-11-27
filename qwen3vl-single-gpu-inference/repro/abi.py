"""C ABI and build target contracts shared by the builder and ctypes runtime."""

import ctypes as C

P = C.c_void_p
I = C.c_int
IP = C.POINTER(I)

ABI = {
    "w8_backend": {"w8_launch": (I, [P] * 4 + [I] * 3 + [P])},
    "w8_v6": {"w8_v6_launch": (I, [P] * 4 + [I] * 3 + [P])},
    "w8_v6b": {"w8_v6b_launch": (I, [P] * 4 + [I] * 3 + [P])},
    "w8_v6c": {"w8_v6c_launch": (I, [P] * 4 + [I] * 3 + [P]),
               "w8_v6c_occupancy": (I, [I, I, IP, IP, IP])},
    "w8_v6d": {"w8_v6d_launch": (I, [P] * 4 + [I] * 3 + [P]),
               "w8_v6d_occupancy": (I, [I, I, IP, IP, IP])},
    "w8_v6e": {"w8_v6e_launch": (I, [P] * 4 + [I] * 3 + [P])},
    "w8_v7": {"w8_v7_launch": (I, [P] * 5), "swiglu_launch": (I, [P] * 3)},
    "cutlass_int8": {"gemm_create": (P, [I] * 4 + [P] * 4 + [IP]),
                     "gemm_run": (I, [P, P]), "gemm_destroy": (None, [P])},
}
V7 = ("w8_v7", "w8_v6c")
BACKENDS = {"b2": (), "b4": (*V7, "cutlass_int8"), "b5": V7}
TARGETS = {"b2": (), "v7": V7, "hybrid": BACKENDS["b4"],
           "legacy": tuple(name for name in ABI if name not in (*V7, "cutlass_int8")),
           "all": tuple(ABI)}


def filename(name):
    return f"lib{name}.so"


def source_filename(name):
    return "cutlass_bridge.cu" if name == "cutlass_int8" else f"{name}.cu"
