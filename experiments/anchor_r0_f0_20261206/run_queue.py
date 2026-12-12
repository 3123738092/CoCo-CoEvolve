"""Run the fresh-R0 experiment DAG on idle A800s without replacing live jobs."""
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
MODES = ("group_mc", "single_matched")
ROUTES = ("alternating", "sequential")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def status(action, mode):
    path = ROOT / "jobs" / f"{action}-{mode}" / "STATUS.tsv"
    if not path.is_file():
        return {}
    timestamp, pid, stage, result = path.read_text().rstrip().split("\t", 3)
    return dict(time=timestamp, pid=int(pid), stage=stage, result=result)


def live_gpu(node, state):
    if not state or state["result"].startswith("exit:"):
        return None
    try:
        arguments = Path(f"/proc/{state['pid']}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    expected = [str(ROOT / "run_node.sh").encode(), *(item.encode() for item in node)]
    if len(arguments) == 5 and arguments[1:4] == expected and arguments[4].isdigit():
        return int(arguments[4])
    return None


def idle_devices():
    line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True)
    devices = {}
    for entry in line.splitlines():
        gpu, name, used, util = (part.strip() for part in entry.split(","))
        if "A800" in name:
            devices[int(gpu)] = dict(memory_mib=int(used), utilization=int(util))
    return devices


def retryable(node, state, code):
    if code == 75:
        return True
    if code != 1:
        return False
    log = ROOT / "jobs" / "-".join(node) / "run.log"
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-45:])
    return (state.get("stage") == "occupied_gpu"
            or "Free memory on device" in tail and "gpu memory utilization" in tail
            or "CUDA out of memory" in tail
            or (state.get("stage") == "R100_historical_scoring"
                and "No such file or directory: 'F5/adapter_config.json'" in tail))


def claim_local_first():
    with (ROOT / "first_owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = ROOT / "external_first.json"
        current = json.loads(path.read_text()) if path.is_file() else {}
        if current.get("state") in {"assigned", "running", "imported"}:
            return False
        if current.get("state") != "local":
            write_json(path, dict(state="local", host="80"))
        return True


def run():
    dependencies = {("first", "group_mc"): (), ("first", "single_matched"): (("first", "group_mc"),)}
    gates = tuple(dependencies)
    for mode in MODES:
        dependencies["prefix", mode] = gates
    for route in ROUTES:
        for mode in MODES:
            dependencies[route, mode] = (("prefix", mode),)
    active, failures, attempts, finished = {}, {}, {}, set()
    repeated_idle = set()
    first_audited = False
    for node in dependencies:
        state = status(*node)
        if state.get("stage") == "complete" and state.get("result") == "exit:0":
            finished.add(node)
        elif (gpu := live_gpu(node, state)) is not None:
            active[node] = gpu, state["pid"], None
            attempts[node] = 1
            print(datetime.now().astimezone().isoformat(timespec="seconds"), "adopted", node, gpu,
                  state["pid"], flush=True)
    while True:
        devices = idle_devices()
        external = ROOT / "external_first.json"
        external_state = json.loads(external.read_text()) if external.is_file() else {}
        prefix_marker = ROOT / "external_prefix.json"
        prefix_state = json.loads(prefix_marker.read_text()) if prefix_marker.is_file() else {}
        f1_marker = ROOT / "external_f1.json"
        f1_state = json.loads(f1_marker.read_text()) if f1_marker.is_file() else {}
        if external_state.get("state") == "imported":
            finished.update(gates)
        for mode in MODES:
            if prefix_state.get(mode, {}).get("state") == "imported":
                finished.add(("prefix", mode))
        for node, (gpu, pid, process) in list(active.items()):
            state = status(*node)
            if process is None:
                if state.get("pid") == pid and live_gpu(node, state) is not None:
                    continue
                outcome = state.get("result", "") if state.get("pid") == pid else ""
                result = int(outcome.removeprefix("exit:")) if outcome.startswith("exit:") else 1
            else:
                result = process.poll()
                if result is None:
                    continue
                state = status(*node)
            del active[node]
            if result == 0 and state.get("stage") == "complete" and state.get("result") == "exit:0":
                finished.add(node)
            elif not retryable(node, state, result) or attempts[node] >= 3:
                failures[node] = result
            print(datetime.now().astimezone().isoformat(timespec="seconds"), node, gpu, result, flush=True)
        if not first_audited and all(node in finished for node in gates):
            subprocess.run(["python3", str(ROOT / "audit.py"), "first"], check=True)
            first_audited = True
        already = {gpu for gpu, _, _ in active.values()}
        idle = {gpu for gpu, row in devices.items()
                if gpu not in already and row["memory_mib"] <= 512 and row["utilization"] <= 5}
        ready = [n for n, deps in dependencies.items()
                 if n not in active and n not in finished and n not in failures and all(d in finished for d in deps)]
        if not first_audited:
            ready = [node for node in ready if node[0] == "first"]
        reserved_external = external_state.get("state") in {"assigned", "running"}
        if reserved_external:
            ready = [node for node in ready if node not in gates]
        ready = [node for node in ready if node[0] != "prefix"
                 or prefix_state.get(node[1], {}).get("state") not in {"assigned", "running"}]
        ready = [node for node in ready if node[0] != "alternating"
                 or f1_state.get(node[1], {}).get("state") not in {"assigned", "running"}]
        start = ROOT / "start/r0_receipt.json"
        if start.is_file():
            for node, gpu in zip(ready, sorted(idle & repeated_idle)):
                if node in gates and not claim_local_first():
                    continue
                work = ROOT / "jobs" / "-".join(node)
                work.mkdir(parents=True, exist_ok=True)
                with (work / "run.log").open("ab") as log:
                    process = subprocess.Popen(["bash", str(ROOT / "run_node.sh"), *node, str(gpu)],
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                               close_fds=True)
                active[node] = gpu, process.pid, process
                attempts[node] = attempts.get(node, 0) + 1
                print(datetime.now().astimezone().isoformat(timespec="seconds"), node, gpu, process.pid, flush=True)
        elif (ROOT / "init.pid").is_file():
            pid = int((ROOT / "init.pid").read_text())
            if not Path(f"/proc/{pid}/cmdline").exists() or not Path(f"/proc/{pid}/cmdline").read_bytes():
                raise RuntimeError("R0 initialization exited without its sealed receipt")
        snapshot = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                        r0_ready=start.is_file(), first_step_audited=first_audited,
                        jobs={"-".join(node): dict(status(*node), gpu=active[node][0], launcher=active[node][1])
                              if node in active else status(*node) for node in dependencies},
                        ready=["-".join(n) for n in ready if n not in active],
                        finished=sorted("-".join(n) for n in finished),
                        failed={"-".join(n): code for n, code in failures.items()}, devices=devices,
                        external_first=external_state, external_prefix=prefix_state, external_f1=f1_state)
        write_json(ROOT / "progress.json", snapshot)
        if len(finished) == len(dependencies):
            subprocess.run(["python3", str(ROOT / "audit.py"), "final"], check=True)
            return
        if failures and not active and not ready:
            raise RuntimeError("A prerequisite failed. See progress.json and stage logs.")
        repeated_idle = idle - {gpu for gpu, _, _ in active.values()}
        time.sleep(15)


if __name__ == "__main__":
    with (ROOT / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
