import jsbsim
from pathlib import Path
import os
root = Path(__file__).resolve().parent
xml = root / "aircraft" / "x8" / "x8.xml"
print(root, xml.exists())
fdm = jsbsim.FGFDMExec(str(root))
fdm.set_debug_level(1)
fdm.load_model("x8")
fdm.set_dt(1/120)

for key in ["fcs", "propulsion", "atmosphere"]:
    print(key, fdm.query_property_catalog(key))