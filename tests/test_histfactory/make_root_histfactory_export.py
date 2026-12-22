"""Build the ROOT HistFactory HS3 v0.3 export and ROOT's reference NLLs for pyhs3's tests.

Written for ROOT 6.42.02, whose ``RooJSONFactoryWSTool`` writes HS3 v0.3.
Run it in an environment with ROOT's Python bindings, e.g. a pixi workspace
with ``root ==6.42.02`` and ``python 3.12.*`` from conda-forge:

    python make_root_histfactory_export.py <output directory>

It writes two files into the output directory:

- ``root_histfactory_hs3.json``: the workspace, exported with
  ``RooJSONFactoryWSTool.exportJSONtoString``.
- ``root_histfactory_nll.json``: ROOT's version and, for each point, the
  parameters it changes from the initial values and ROOT's NLL there, both
  on the workspace ROOT built and on the workspace it re-imported from the
  export.

The model has two channels:

- ``SR``, 3 bins: ``signal`` (``normfactor`` ``mu``, the POI, and ``lumi``)
  and ``background`` (``normsys``, ``histosys`` and a Poisson ``staterror``).
- ``CR``, 2 bins: ``background`` (``normsys``, ``lumi`` and a Gauss
  ``staterror``) and ``multijet`` (``shapefactor``).

Each NLL is ``createNLL`` on the observed data ``obsData`` with
``Offset("none")``, so it is absolute, evaluated without fitting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import ROOT

HF = ROOT.RooStats.HistFactory


def histogram(name, contents, errors=None):
    """A TH1D with one bin per entry of ``contents`` on [0, len(contents))."""
    hist = ROOT.TH1D(name, name, len(contents), 0.0, float(len(contents)))
    hist.SetDirectory(0)
    # HistFactory keeps a bare pointer to the histogram, so Python must not
    # delete it when the returned reference goes away.
    ROOT.SetOwnership(hist, False)
    for i, content in enumerate(contents, start=1):
        hist.SetBinContent(i, content)
        hist.SetBinError(i, errors[i - 1] if errors else 0.0)
    return hist


def build_measurement():
    """The two-channel HistFactory measurement described in the module docstring."""
    meas = HF.Measurement("meas", "meas")
    meas.SetPOI("mu")
    meas.SetLumi(1.0)
    meas.SetLumiRelErr(0.02)

    sr = HF.Channel("SR")
    sr.SetData(histogram("SR_data", [14.0, 22.0, 9.0]))
    sr.SetStatErrorConfig(0.0, "Poisson")

    sr_signal = HF.Sample("signal")
    sr_signal.SetHisto(histogram("SR_signal", [2.0, 5.0, 3.0]))
    sr_signal.SetNormalizeByTheory(True)
    sr_signal.AddNormFactor("mu", 1.0, -5.0, 10.0)
    sr.AddSample(sr_signal)

    sr_background = HF.Sample("background")
    sr_background.SetHisto(
        histogram("SR_background", [10.0, 15.0, 7.0], errors=[1.0, 2.0, 1.5])
    )
    sr_background.SetNormalizeByTheory(False)
    sr_background.AddOverallSys("bkg_norm", 0.9, 1.12)
    shape = HF.HistoSys()
    shape.SetName("bkg_shape")
    shape.SetHistoLow(histogram("SR_background_shape_dn", [11.0, 14.0, 6.0]))
    shape.SetHistoHigh(histogram("SR_background_shape_up", [9.0, 16.5, 7.5]))
    sr_background.AddHistoSys(shape)
    sr_background.ActivateStatError()
    sr.AddSample(sr_background)

    cr = HF.Channel("CR")
    cr.SetData(histogram("CR_data", [52.0, 31.0]))
    cr.SetStatErrorConfig(0.0, "Gaussian")

    cr_background = HF.Sample("background")
    cr_background.SetHisto(histogram("CR_background", [40.0, 25.0], errors=[3.0, 2.5]))
    cr_background.SetNormalizeByTheory(True)
    cr_background.AddOverallSys("bkg_norm", 0.9, 1.12)
    cr_background.ActivateStatError()
    cr.AddSample(cr_background)

    cr_multijet = HF.Sample("multijet")
    cr_multijet.SetHisto(histogram("CR_multijet", [8.0, 5.0]))
    cr_multijet.SetNormalizeByTheory(False)
    cr_multijet.AddShapeFactor("mj_shape")
    cr.AddSample(cr_multijet)

    meas.AddChannel(sr)
    meas.AddChannel(cr)
    return meas


# The parameters each point changes from the initial values: the POI up and
# down, a constrained nuisance parameter, a Poisson staterror gamma, a Gauss
# staterror gamma, and a shapefactor gamma with lumi.
POINTS = {
    "initial": {},
    "mu_up": {"mu": 1.5},
    "mu_down": {"mu": 0.5},
    "alpha_shifted": {"alpha_bkg_shape": 0.7, "alpha_bkg_norm": -0.4},
    "staterror_poisson_shifted": {"gamma_stat_SR_bin_1": 1.08},
    "staterror_gauss_shifted": {"gamma_stat_CR_bin_0": 0.95},
    "shapefactor_lumi_shifted": {"gamma_mj_shape_bin_1": 1.3, "Lumi": 1.01},
}


def nll_values(ws, mc, data):
    """ROOT's NLL of ``mc``'s pdf on ``data`` at each of POINTS."""
    pdf = mc.GetPdf()
    nll = pdf.createNLL(
        data,
        ROOT.RooFit.GlobalObservables(mc.GetGlobalObservables()),
        ROOT.RooFit.Offset("none"),
        ROOT.RooFit.EvalBackend("cpu"),
    )
    params = pdf.getParameters(data)
    initial = params.snapshot()
    values = {}
    for label, overrides in POINTS.items():
        params.assign(initial)
        for name, value in overrides.items():
            var = ws.var(name)
            if not var:
                sys.exit(f"no variable {name}")
            var.setVal(value)
        values[label] = nll.getVal()
    params.assign(initial)
    return values, {p.GetName(): p.getVal() for p in initial}


def main(out_dir):
    out_dir = Path(out_dir)
    meas = build_measurement()
    ws = HF.HistoToWorkspaceFactoryFast.MakeCombinedModel(meas)
    mc = ws.obj("ModelConfig")
    data = ws.data("obsData")
    root_nll, initial = nll_values(ws, mc, data)

    export = ROOT.RooJSONFactoryWSTool(ws).exportJSONtoString()
    (out_dir / "root_histfactory_hs3.json").write_text(export, encoding="utf-8")

    # Re-import the export into a fresh workspace and evaluate the same points.
    ws2 = ROOT.RooWorkspace("reimported")
    if not ROOT.RooJSONFactoryWSTool(ws2).importJSONfromString(export):
        sys.exit("re-import failed")
    roundtrip_nll, _ = nll_values(ws2, ws2.obj("ModelConfig"), ws2.data("obsData"))

    out = {
        "root": ROOT.gROOT.GetVersion(),
        "initial": initial,
        "points": {
            label: {
                "overrides": POINTS[label],
                "nll": root_nll[label],
                "nll_roundtrip": roundtrip_nll[label],
            }
            for label in POINTS
        },
    }
    (out_dir / "root_histfactory_nll.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    for label, point in out["points"].items():
        print(label, repr(point["nll"]), repr(point["nll_roundtrip"]))


if __name__ == "__main__":
    main(sys.argv[1])
