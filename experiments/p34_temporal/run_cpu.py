import sys
import runpy
import torch

assert not torch.cuda.is_available()

original_load = torch.load

def cpu_load(*args, **kwargs):

    if len(args) < 2 and kwargs.get("map_location") is None:
        kwargs["map_location"] = "cpu"
        print("[CPU CHECKPOINT MAPPING]", flush=True)

    return original_load(*args, **kwargs)

torch.load = cpu_load

target = sys.argv[1]
sys.argv = sys.argv[1:]

try:
    runpy.run_path(target, run_name="__main__")
finally:
    torch.load = original_load
