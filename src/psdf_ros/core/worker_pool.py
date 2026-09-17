"""Worker signal handling and bounded cleanup for ROS-hosted RDA pools."""

import signal
import threading
import time


def initialize_worker(initializer, initargs):
    """Keep ROS shutdown hooks in the parent and make terminate() effective."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if initializer is not None:
        initializer(*initargs)


def ros_worker_pool(processes=None, initializer=None, initargs=(), **kwargs):
    """Preserve RDA's pathos Pool and solver initializer, with worker signals."""
    from pathos.multiprocessing import Pool

    return Pool(processes=processes, initializer=initialize_worker,
                initargs=(initializer, initargs), **kwargs)


def stop_worker_pool(pool, timeout=3.0, kill_timeout=1.0):
    """Terminate/reap a pool within a wall-time budget; return forced worker PIDs.

    Pool.terminate() itself joins workers, so putting a timeout only around
    Pool.join() cannot bound shutdown. Run both in a daemon thread and escalate
    only this pool's workers if cleanup stalls. Never wait on the solver lock.
    """
    workers = list(pool._pool)
    done = threading.Event()
    errors = []

    def terminate():
        try:
            pool.terminate()
            pool.join()
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    threading.Thread(target=terminate, name="rda_pool_shutdown", daemon=True).start()
    done.wait(timeout)
    forced = []
    # Also inspect the current list in case a worker was replaced just as
    # termination began. Process objects prevent signalling a reused bare PID.
    workers = list(dict.fromkeys(workers + list(pool._pool)))
    for worker in workers:
        if worker.is_alive():
            forced.append(worker.pid)
            worker.kill()
    deadline = time.monotonic() + kill_timeout
    done.wait(max(0.0, deadline - time.monotonic()))
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))
    remaining = [worker.pid for worker in workers if worker.is_alive()]
    if remaining or not done.is_set():
        raise RuntimeError("RDA pool cleanup timed out (remaining workers: %s)" % remaining)
    if errors:
        raise RuntimeError("RDA pool cleanup failed: %s" % errors[0]) from errors[0]
    return forced
