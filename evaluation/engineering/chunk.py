"""Bound a worker process and all descendants; completed atomic checkpoints survive timeout."""
import os, signal, subprocess, time

def bounded_run(cmd,seconds,log_path=None):
    if log_path is None: return _bounded_run(cmd,seconds,None)
    from pathlib import Path
    path=Path(log_path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w") as log: return _bounded_run(cmd,seconds,log)

def _bounded_run(cmd,seconds,log):
    proc=subprocess.Popen(cmd,start_new_session=True,stdout=log,stderr=subprocess.STDOUT if log is not None else None)
    try:
        return {'returncode':proc.wait(timeout=max(0.1,seconds)), 'timeout':False}
    except (subprocess.TimeoutExpired,KeyboardInterrupt) as ex:
        # Kill the entire process group, including compiler/pip children. Never wait for a stuck generation.
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=4)
        except subprocess.TimeoutExpired: pass
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait(timeout=5)
        return {'returncode':proc.returncode,'timeout':isinstance(ex,subprocess.TimeoutExpired),'interrupted':isinstance(ex,KeyboardInterrupt)}
