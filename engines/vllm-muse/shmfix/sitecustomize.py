# Keeps tensor parallel within a small /dev/shm. Loaded through PYTHONPATH.
#
# vLLM's MessageQueue ring chunks (24 MiB x 10 per queue, 4 MiB x 6 for the TP
# group broadcaster) are capped at 1 MiB; larger messages take vLLM's socket
# overflow path. The copy-engine all-reduce of the hostar_ce/pov overlays
# (cear.py) wants a shared host buffer of 8 x VLLM_CE_ALLREDUCE_MAX_BYTES:
# create_shm() is replaced by a memfd of the same size, published as the
# symlink /dev/shm/<name> -> /proc/<pid>/fd/<fd>; the peer's os.open of that
# path reopens the memfd, and cear.py's own unlink removes only the symlink.
import importlib.abc
import importlib.util
import os
import sys

_SHM_BROADCAST = "vllm.distributed.device_communicators.shm_broadcast"
_KEEP = []


class _SmallQueues(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _SHM_BROADCAST:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        orig = spec.loader.exec_module

        def exec_module(m):
            orig(m)
            init = m.MessageQueue.__init__
            d = list(init.__defaults__)
            co = init.__code__
            names = co.co_varnames[: co.co_argcount]
            i = names.index("max_chunk_bytes") - (co.co_argcount - len(d))
            d[i] = 1 << 20
            init.__defaults__ = tuple(d)
            cfpg = m.MessageQueue.create_from_process_group

            def capped(pg, max_chunk_bytes, max_chunks, *a, **k):
                return cfpg(pg, min(max_chunk_bytes, 1 << 20), max_chunks, *a, **k)

            m.MessageQueue.create_from_process_group = staticmethod(capped)

        spec.loader.exec_module = exec_module
        return spec


class _MemfdCopyEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "cear":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        orig = spec.loader.exec_module

        def exec_module(m):
            orig(m)

            def create_shm(name, cap):
                fd = os.memfd_create(name)
                os.ftruncate(fd, m.shm_size(cap))
                _KEEP.append(fd)
                os.symlink(f"/proc/{os.getpid()}/fd/{fd}", f"/dev/shm/{name}")

            m.create_shm = create_shm

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _SmallQueues())
sys.meta_path.insert(0, _MemfdCopyEngine())
