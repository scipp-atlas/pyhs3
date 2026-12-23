.. diataxis: how-to
.. status: implemented

Plot Data and Samples as Histograms
===================================

You have binned or unbinned data, or HistFactory samples and channels, and
want to plot them. Each of these classes has a ``to_hist()`` method that
returns a `hist.Hist <https://hist.readthedocs.io/en/latest/>`_, which you
plot with its ``plot()`` method or with matplotlib. ``hist.Hist.plot()``
needs the ``plot`` extra:

.. code-block:: console

   $ pip install 'pyhs3[plot]'

The examples below assume ``import matplotlib.pyplot as plt``.

Plot binned data
----------------

:meth:`~pyhs3.data.BinnedData.to_hist` keeps the binning of the data's axes
and, when the data has an uncertainty, stores its ``sigma`` as the variance
of each bin.

1D Regular Binning
~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import BinnedData
   from pyhs3.axes import RegularAxis

   # Create binned data with regular binning
   data = BinnedData(
       name="example",
       type="binned",
       contents=[10.0, 20.0, 15.0, 25.0, 18.0],
       axes=[RegularAxis(name="x", min=0.0, max=5.0, nbins=5)]
   )

   # Convert to hist and plot
   h = data.to_hist()
   h.plot(histtype="fill", alpha=0.7, label="Signal")
   plt.xlabel("x")
   plt.ylabel("Events")
   plt.legend()
   plt.title("1D Regular Binning")

1D Irregular Binning
~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import BinnedData
   from pyhs3.axes import IrregularAxis

   # Create binned data with variable-width bins
   data = BinnedData(
       name="variable_bins",
       type="binned",
       contents=[5.0, 15.0, 8.0],
       axes=[IrregularAxis(name="pt", edges=[0.0, 10.0, 50.0, 100.0])]
   )

   # Convert to hist and plot
   h = data.to_hist()
   h.plot(histtype="step", linewidth=2, label="pT distribution")
   plt.xlabel("pT [GeV]")
   plt.ylabel("Events")
   plt.legend()
   plt.title("Variable-Width Bins")

Binned Data with Uncertainties
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import BinnedData, GaussianUncertainty
   from pyhs3.axes import RegularAxis

   # Create binned data with uncertainties
   contents = [12.5, 18.3, 15.7, 22.1, 19.4]
   sigma = [3.5, 4.3, 4.0, 4.7, 4.4]

   data = BinnedData(
       name="with_errors",
       type="binned",
       contents=contents,
       axes=[RegularAxis(name="mass", min=100.0, max=150.0, nbins=5)],
       uncertainty=GaussianUncertainty(type="gaussian_uncertainty", sigma=sigma)
   )

   # Convert to hist and plot with error bars
   h = data.to_hist()
   h.plot(yerr=True, histtype="errorbar", marker="o", label="Data")
   plt.xlabel("Mass [GeV]")
   plt.ylabel("Events")
   plt.legend()
   plt.title("Histogram with Uncertainties")

2D Histograms
~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import BinnedData
   from pyhs3.axes import RegularAxis

   # Create 2D binned data (3x4 = 12 bins)
   contents = [1.0, 2.0, 3.0, 4.0,
               5.0, 6.0, 7.0, 8.0,
               9.0, 10.0, 11.0, 12.0]

   data = BinnedData(
       name="2d_hist",
       type="binned",
       contents=contents,
       axes=[
           RegularAxis(name="x", min=0.0, max=3.0, nbins=3),
           RegularAxis(name="y", min=0.0, max=4.0, nbins=4),
       ]
   )

   # Convert to hist and plot as heatmap
   h = data.to_hist()
   plt.pcolormesh(*h.axes.edges.T, h.values().T, cmap="viridis")
   plt.colorbar(label="Events")
   plt.xlabel("x")
   plt.ylabel("y")
   plt.title("2D Histogram")

Plot unbinned data
------------------

:meth:`~pyhs3.data.UnbinnedData.to_hist` bins the entries into ``nbins``
regular bins per continuous axis (50 unless you pass ``nbins``), between the
axis bounds, and applies the weights when the data has them.

1D Unbinned Data
~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import UnbinnedData
   from pyhs3.axes import UnbinnedAxis

   # Create unbinned data points
   entries = [[0.5], [1.2], [1.8], [2.3], [0.9], [1.5], [2.7], [1.1]]

   data = UnbinnedData(
       name="events",
       type="unbinned",
       entries=entries,
       axes=[UnbinnedAxis(name="x", min=0.0, max=3.0)]
   )

   # Convert to hist by binning the entries
   h = data.to_hist(nbins=6)
   h.plot(histtype="fill", alpha=0.6, label="Unbinned → Binned")
   plt.xlabel("x")
   plt.ylabel("Entries")
   plt.legend()
   plt.title("Binning Unbinned Data")

Unbinned Data with Weights
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import UnbinnedData
   from pyhs3.axes import UnbinnedAxis

   # Create weighted unbinned data
   entries = [[0.5], [1.2], [1.8], [2.3], [0.9]]
   weights = [1.0, 2.0, 1.5, 0.8, 1.2]  # Weight for each entry

   data = UnbinnedData(
       name="weighted_events",
       type="unbinned",
       entries=entries,
       axes=[UnbinnedAxis(name="x", min=0.0, max=3.0)],
       weights=weights
   )

   # Convert to hist (weights are applied)
   h = data.to_hist(nbins=6)
   h.plot(histtype="step", linewidth=2, label="Weighted Events")
   plt.xlabel("x")
   plt.ylabel("Weighted Events")
   plt.legend()
   plt.title("Weighted Unbinned Data")

2D Unbinned Data
~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.data import UnbinnedData
   from pyhs3.axes import UnbinnedAxis

   # Create 2D unbinned data points
   entries = [
       [0.5, 0.8], [1.2, 1.5], [1.8, 0.3],
       [2.3, 2.7], [0.9, 1.2], [1.5, 2.1]
   ]

   data = UnbinnedData(
       name="2d_events",
       type="unbinned",
       entries=entries,
       axes=[
           UnbinnedAxis(name="x", min=0.0, max=3.0),
           UnbinnedAxis(name="y", min=0.0, max=3.0),
       ]
   )

   # Convert to 2D histogram
   h = data.to_hist(nbins=6)
   plt.pcolormesh(*h.axes.edges.T, h.values().T, cmap="plasma")
   plt.colorbar(label="Events")
   plt.xlabel("x")
   plt.ylabel("y")
   plt.title("2D Unbinned Data Binned")

Plot a HistFactory sample
-------------------------

A sample stores its bin contents and errors but no axes, so
:meth:`~pyhs3.distributions.histfactory.samples.Sample.to_hist` takes the
binning as a ``BinnedAxes``, usually the axes of the channel the sample
belongs to.

Basic Sample Conversion
~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.distributions.histfactory.samples import Sample
   from pyhs3.axes import BinnedAxes

   # Create a HistFactory sample
   sample = Sample(
       name="signal",
       data={
           "contents": [10.0, 20.0, 15.0, 25.0],
           "errors": [3.0, 4.0, 3.5, 4.5]
       }
   )

   # Provide axes for binning
   axes = BinnedAxes([{"name": "mass", "min": 100.0, "max": 140.0, "nbins": 4}])

   # Convert to hist
   h = sample.to_hist(axes)
   h.plot(yerr=True, histtype="errorbar", marker="s", label=sample.name)
   plt.xlabel("mass [GeV]")
   plt.ylabel("Events")
   plt.legend()
   plt.title("HistFactory Sample")

Comparing Multiple Samples
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.distributions.histfactory.samples import Sample
   from pyhs3.axes import BinnedAxes

   # Create multiple samples
   signal = Sample(
       name="Signal",
       data={"contents": [5.0, 8.0, 12.0, 7.0], "errors": [2.0, 2.5, 3.0, 2.3]}
   )

   background = Sample(
       name="Background",
       data={"contents": [15.0, 18.0, 14.0, 16.0], "errors": [3.5, 4.0, 3.7, 3.9]}
   )

   # Common axes for both samples
   axes = BinnedAxes([{"name": "observable", "min": 0.0, "max": 4.0, "nbins": 4}])

   # Convert and plot both
   h_signal = signal.to_hist(axes)
   h_background = background.to_hist(axes)

   h_signal.plot(histtype="step", linewidth=2, label=signal.name)
   h_background.plot(histtype="step", linewidth=2, label=background.name)
   plt.xlabel("Observable")
   plt.ylabel("Events")
   plt.legend()
   plt.title("Signal vs Background")

Plot a HistFactory channel
--------------------------

:meth:`~pyhs3.distributions.HistFactoryDistChannel.to_hist` returns one
histogram for all samples of the channel: a categorical ``process`` axis of
sample names comes first, followed by the channel's binning axes. Select a
sample by name, as in ``h["signal", :]``.

Basic Channel Conversion
~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.distributions import HistFactoryDistChannel

   # Create a HistFactory channel with multiple samples
   channel = HistFactoryDistChannel(
       name="SR",
       axes=[{"name": "mass", "min": 100.0, "max": 150.0, "nbins": 5}],
       samples=[
           {
               "name": "signal",
               "data": {"contents": [5.0, 8.0, 12.0, 7.0, 3.0], "errors": [2.0, 2.5, 3.0, 2.3, 1.5]},
               "modifiers": []
           },
           {
               "name": "background",
               "data": {"contents": [15.0, 18.0, 14.0, 16.0, 12.0], "errors": [3.5, 4.0, 3.7, 3.9, 3.2]},
               "modifiers": []
           }
       ]
   )

   # Convert to hist - creates histogram with categorical "process" axis
   h = channel.to_hist()

   # Plot both samples from the single histogram
   h["signal", :].plot(histtype="step", linewidth=2, label="Signal")
   h["background", :].plot(histtype="step", linewidth=2, label="Background")
   plt.xlabel("mass [GeV]")
   plt.ylabel("Events")
   plt.legend()
   plt.title("HistFactory Channel")

Stacked Histogram from Channel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source:

   from pyhs3.distributions import HistFactoryDistChannel

   # Create channel with multiple background processes
   channel = HistFactoryDistChannel(
       name="channel",
       axes=[{"name": "observable", "min": 0.0, "max": 4.0, "nbins": 4}],
       samples=[
           {
               "name": "Signal",
               "data": {"contents": [3.0, 5.0, 7.0, 4.0], "errors": [1.5, 2.0, 2.5, 1.8]},
               "modifiers": []
           },
           {
               "name": "QCD",
               "data": {"contents": [20.0, 18.0, 15.0, 12.0], "errors": [4.0, 3.8, 3.5, 3.2]},
               "modifiers": []
           },
           {
               "name": "W+jets",
               "data": {"contents": [15.0, 12.0, 10.0, 8.0], "errors": [3.5, 3.2, 3.0, 2.8]},
               "modifiers": []
           }
       ]
   )

   h = channel.to_hist()

   # Select each process from the categorical axis
   signal = h["Signal", :]
   qcd = h["QCD", :]
   wjets = h["W+jets", :]

   # Plot stacked backgrounds
   plt.stairs(wjets.values(), wjets.axes[0].edges, fill=True, label="W+jets", alpha=0.7)
   plt.stairs(wjets.values() + qcd.values(), wjets.axes[0].edges, fill=True, label="QCD", alpha=0.7)

   # Overlay signal
   signal.plot(histtype="step", linewidth=2, color="red", label="Signal")

   plt.xlabel("Observable")
   plt.ylabel("Events")
   plt.legend()
   plt.title("Stacked HistFactory Channel")

Correlations are not plotted
----------------------------

``hist.Hist`` stores one variance per bin and has no place for correlations.
:meth:`~pyhs3.data.BinnedData.to_hist` of data with a ``GaussianUncertainty``
keeps the ``sigma`` of each bin and drops the correlation matrix, so keep
the ``BinnedData`` object if you need it.

Further reading
---------------

- `hist documentation <https://hist.readthedocs.io/>`_, for rebinning,
  slicing and styling a ``hist.Hist``
- :doc:`/howto/evaluate_and_visualize_from_the_cli`, to plot data from the
  command line
