"""Use the standard job recorder after rechecking physical predecessor reservations."""
from functools import wraps
from pathlib import Path
import socket
from unittest.mock import patch
from device_policy import Reservations, launcher, p, OPS


def main():
    args=launcher.parser().parse_args()
    if socket.gethostname()!=p.HOST or Path(args.root).parent!=OPS or list(args.gpus or [])!=['5','6'] or args.resume:raise ValueError('Unexpected launcher host, phase, or recovery request')
    policy=Reservations();standard=launcher.job_gpu_candidates
    @wraps(standard)
    def available(job,devices,selected,*rest,**kwargs):
        return standard(job,devices,set(selected)&policy.allowed(devices),*rest,**kwargs)
    with patch.object(launcher,'job_gpu_candidates',available):return launcher.run(args)

if __name__=='__main__':raise SystemExit(main())
