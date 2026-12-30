"""ngspice helpers: model-card parameterisation, netlist execution and output parsing."""
import re
import subprocess
import tempfile
from pathlib import Path

import config as C

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def _split_models(text):
    """Return (header, nmos_block, pmos_block) of a PTM model file."""
    i_n = re.search(r"^\.model\s+nmos", text, re.M | re.I).start()
    i_p = re.search(r"^\.model\s+pmos", text, re.M | re.I).start()
    return text[:i_n], text[i_n:i_p], text[i_p:]


def _param_re(name):
    # match "name = value" but not e.g. xjbvs when looking for xj
    return re.compile(rf"(?<![A-Za-z0-9_]){name}(\s*=\s*)({_NUM})", re.I)


def nominal_params(model_file=C.MODEL_FILE):
    """Nominal process parameters {'n': {...}, 'p': {...}} read from the model file."""
    _, nblk, pblk = _split_models(Path(model_file).read_text())
    out = {}
    for tag, blk in (("n", nblk), ("p", pblk)):
        out[tag] = {k: float(_param_re(k).search(blk).group(2)) for k in C.PROC_PARAMS}
    return out


def write_param_model(dst, model_file=C.MODEL_FILE):
    """Copy the model file with vth0/toxe/ndep/u0/xj replaced by netlist
    parameters ({n_vth0}, {p_toxe}, ...), so each netlist sets its own corner."""
    head, nblk, pblk = _split_models(Path(model_file).read_text())
    for k in C.PROC_PARAMS:
        nblk = _param_re(k).sub(rf"{k}\g<1>{{n_{k}}}", nblk, count=1)
        pblk = _param_re(k).sub(rf"{k}\g<1>{{p_{k}}}", pblk, count=1)
    Path(dst).write_text(head + nblk + pblk)
    return Path(dst)


PARAM_MODEL = write_param_model(C.NETLIST_DIR / f"{C.TECH}_param.pm")


def param_lines(nproc, pproc):
    """.param lines that set both device corners (dicts keyed by PROC_PARAMS)."""
    items = [f"n_{k}={nproc[k]:.8e}" for k in C.PROC_PARAMS]
    items += [f"p_{k}={pproc[k]:.8e}" for k in C.PROC_PARAMS]
    return "\n".join(f".param {it}" for it in items)


def run(netlist_text, timeout=120):
    """Run ngspice in batch mode and return stdout."""
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as f:
        f.write(netlist_text)
        path = f.name
    try:
        r = subprocess.run(["ngspice", "-b", path], capture_output=True, text=True,
                           timeout=timeout)
    finally:
        Path(path).unlink(missing_ok=True)
    if "error" in r.stdout.lower() and "=" not in r.stdout:
        raise RuntimeError(r.stdout + r.stderr)
    return r.stdout


_PRINT_RE = re.compile(rf"^\s*([A-Za-z0-9_#()\[\].@:]+)\s*=\s*({_NUM})\s*$", re.M)


def parse_prints(stdout):
    """All `name = value` lines from ngspice `print` output, in order."""
    return [(m.group(1).lower(), float(m.group(2))) for m in _PRINT_RE.finditer(stdout)]
