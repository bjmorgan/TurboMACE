"""x86 diagnostics for the conv channel dispatch (not part of the suite): default against TM_CONV_CC=0."""
import itertools
import pathlib
import sys
import tempfile

import numpy as np

T = pathlib.Path(__file__).parent
sys.path[:0] = [str(T), str(T / "backends" / "cpu")]
import test_cpu_conv_channels as cc  # noqa: E402

tmp = pathlib.Path(tempfile.mkdtemp())
names = ["c16", "c12", "c32"]
cases, progs = cc._export(tmp, [c for c in cc.CC_CASES if c[0] in names])
P = (tmp, cases, progs)
for isa, onepass, threads in itertools.product(("auto", "v3", "base"), ("1", "0"), ("1", "4")):
    env = {"TM_ISA": isa, "TM_CONV_ONEPASS": onepass, "OMP_NUM_THREADS": threads}
    ref = cc._run(P, names, dict(env, TM_CONV_CC="0"))
    got = cc._run(P, names, env)
    d = {k: float(np.abs(got[k] - ref[k]).max()) for k in got if got[k].tobytes() != ref[k].tobytes()}
    print(f"isa={isa} onepass={onepass} threads={threads}: {len(got)} arrays, cc-vs-0 {d or 'identical'}", flush=True)
