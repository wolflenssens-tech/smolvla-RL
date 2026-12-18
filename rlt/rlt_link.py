"""Request/reply between laptop and server over Zenoh (the same library and tunnel as your normal inference)."""
import traceback

import msgpack
import numpy as np

from lerobot.transport.zenoh import ZenohConfig, ZenohTransport

KEY = "rlt/request"
MAX_BYTES = 32 * 1024 * 1024


def pack(obj) -> bytes:
    def default(o):
        if isinstance(o, np.ndarray):
            return {"__nd__": o.tobytes(), "t": o.dtype.str, "s": list(o.shape)}
        raise TypeError(type(o))
    return msgpack.packb(obj, default=default)


def unpack(data: bytes):
    def hook(d):
        return np.frombuffer(d["__nd__"], d["t"]).reshape(d["s"]).copy() if "__nd__" in d else d
    return msgpack.unpackb(data, object_hook=hook)


class Client:
    def __init__(self, endpoint: str):
        self.link = ZenohTransport(ZenohConfig(connect_endpoints=[endpoint], max_payload_bytes=MAX_BYTES)).open()

    def ask(self, what: str, timeout: float = 5.0, **data) -> dict:
        replies = self.link.query(KEY, pack({"what": what, **data}), timeout, congestion_control="block")
        if not replies:
            raise ConnectionError("no reply from the RLT server")
        reply = unpack(replies[0])
        if "error" in reply:
            raise RuntimeError("RLT server error:\n" + reply["error"])
        return reply

    def close(self) -> None:
        self.link.close()


def serve(endpoint: str, handle, stop=lambda: False) -> None:
    """Answer requests one at a time, so learning and acting never compete for the GPU."""
    from queue import Empty

    with ZenohTransport(ZenohConfig(listen_endpoints=[endpoint], max_payload_bytes=MAX_BYTES)) as link:
        requests = link.declare_queryable(KEY, capacity=8, reply_timeout=600.0)
        while not stop():
            try:
                query = requests.get(timeout=0.2)
            except Empty:
                continue
            try:
                reply = handle(unpack(query.payload))
            except Exception:
                traceback.print_exc()
                reply = {"error": traceback.format_exc()[-3000:]}
            query.reply(pack(reply))
