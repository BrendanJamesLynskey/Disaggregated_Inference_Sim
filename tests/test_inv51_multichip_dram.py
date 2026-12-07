"""INV-51: the opt-in GDDR6 placement and the pipeline-split key (``pp_force``) leave every earlier job unchanged."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "examples"))
sys.path.insert(0, str(HERE / "src"))
import memory_hierarchy as mh  # noqa: E402


def test_gddr6_chip_figures():
    d = mh.make_device("gddr6", 0.177)
    assert abs(d.mem_capacity / 1e9 - 32.19) < 0.05 and abs(d.mem_bw - 0.512e12) < 1e6
    assert abs(d.sram_bytes / 1e6 - 190) < 1
    assert mh.make_device("lp8", 0.0).sram_bytes == 0.0 and mh.make_device("lp4-sram", 1.0).sram_bytes > 0


def test_pp_force_is_opt_in():
    base = dict(model="llama3-70b", stack=mh.STACK, placement="lp8", sram_gib=0.0, kv="native", preset="agent", weights_fp8=True, weight_fmt="fp8", tp_force=8)
    _, info = mh.build_cfg(base)
    assert (info["tp"], info["pp"]) == (8, 1)
    _, info = mh.build_cfg(dict(base, tp_force=4, pp_force=4, pp_mb=4))
    assert (info["tp"], info["pp"]) == (4, 4)


def test_eth_mesh_link_registered():
    from disagg_sim.hardware import LINKS, link_at
    k = link_at("eth-mesh", "middle", "ethernet-scale-up")
    assert abs(LINKS[k].latency - 0.8e-6) < 1e-12 and LINKS[k].bandwidth == 200e9
