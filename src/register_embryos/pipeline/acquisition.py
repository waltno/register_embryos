"""Per-channel acquisition settings (laser power, PMT gain, offset, pinhole) from a Nikon A1 ND2.

Settings differ between almost every embryo, even on the same day (checked 2026-12-10), so raw brightness
is only comparable between embryos whose settings match for that gene.  Every measured table carries the
settings so a comparison can check that instead of assuming it.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

_LASER = {"DAPI": 405.0, "FITC": 488.0, "TRITC": 561.0, "Cy5": 640.0, "CY5": 640.0, "A647": 640.0}


def read_acquisition(nd2_path: str | Path) -> Dict[int, dict]:
    """``{plane index: {plane, laser_nm, laser_power, pmt_hv, pmt_offset, pinhole_um}}`` (plane 0 = DAPI)."""
    from nd2reader import ND2Reader

    with ND2Reader(str(nd2_path)) as r:
        ti = r.parser._raw_metadata.image_text_info[b"SLxImageTextInfo"]
        txt = " ".join(v.decode(errors="ignore") for v in ti.values() if isinstance(v, bytes))
    names = re.findall(r"Plane #\d+:\s+Name: (\S+)", txt)
    blocks = re.split(r"Plane #\d+:", txt)[1:]
    out: Dict[int, dict] = {}
    for i, (name, blk) in enumerate(zip(names, blocks)):
        lines = {float(wl): (float(p), int(hv), int(off)) for wl, p, hv, off in re.findall(
            r"CH\d\s+\{Laser Wavelength\}: ([\d.]+)\s+\{Laser Power\}: ([\d.]+)\s+\{PMT HV\}: (\d+)\s+\{PMT Offset\}: (\d+)", blk)}
        pin = re.search(r"\{Pinhole Size\(um\)\}: ([\d.]+)", blk)
        wl = _LASER.get(name)
        p, hv, off = lines.get(wl, (None, None, None))
        out[i] = dict(plane=name, laser_nm=wl, laser_power=p, pmt_hv=hv, pmt_offset=off,
                      pinhole_um=float(pin.group(1)) if pin else None)
    return out


def settings_key(a: dict) -> str:
    """One string per distinct acquisition setting; equal keys = raw brightness comparable."""
    return f"P{a['laser_power']}/HV{a['pmt_hv']}/off{a['pmt_offset']}/pin{a['pinhole_um']}"
