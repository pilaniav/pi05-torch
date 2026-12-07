"""
msgpack + numpy packing for the RL sim client. Must stay identical to the helpers in
src/pi05/serving/websocket_server.py (same format as BEHAVIOR's eval client); a mismatch
fails on the first message.
"""

import functools

import msgpack
import numpy as np


def pack_array(obj):
    """
    msgpack hook: numpy arrays and scalars -> plain dicts (openpi's exact format).
    """
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    """
    msgpack hook: the dicts made by pack_array -> numpy arrays and scalars.
    Arrays are read-only views of the received bytes.
    """
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)