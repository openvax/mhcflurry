# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Class for transforming arbitrary values into percent ranks given a distribution.
"""
import numpy
import pandas


class HistogramPercentRankTransform(object):
    """
    Historical histogram-based CDF lookup, with preserved bin semantics.

    The old PercentRankTransform name remains an alias. New predictor
    calibration defaults to CompactPercentRankTransform; use this class for
    saved-table compatibility or explicitly selected histogram calibration.
    Distinct raw scores can share one step value. Use ``survival=True`` for
    upper-tail percentiles, as required by processing/presentation predictors.
    """

    def __init__(self):
        self.cdf = None
        self.bin_edges = None

    def fit(self, values, bins):
        """
        Fit the transform using the given values (e.g. ic50s).

        Parameters
        ----------
        values : predictions (e.g. ic50 values)
        bins : bins for the cumulative distribution function
            Anything that can be passed to numpy.histogram's "bins" argument
            can be used here.

        Returns
        -------
        HistogramPercentRankTransform
            This fitted instance. Fit a fresh instance for each distribution.
        """
        assert self.cdf is None
        assert self.bin_edges is None
        assert len(values) > 0
        (hist, self.bin_edges) = numpy.histogram(values, bins=bins)
        if len(hist) == 0 or numpy.sum(hist) == 0:
            raise ValueError(
                "Histogram calibration requires at least 2 distinct bin edges "
                "and at least 1 score within the bin range."
            )
        self.cdf = numpy.ones(len(hist) + 3) * numpy.nan
        self.cdf[0] = 0.0
        self.cdf[1] = 0.0
        self.cdf[-1] = 100.0
        numpy.cumsum(hist * 100.0 / numpy.sum(hist), out=self.cdf[2:-1])
        assert not numpy.isnan(self.cdf).any()
        return self

    @classmethod
    def fit_batch_torch(cls, values_2d, bin_edges_1d):
        """Batched GPU fit across multiple distributions.

        Equivalent to calling ``fit(values_2d[i], bins=bin_edges_1d)`` for
        each row i, but vectorized across the row dim — eliminates the
        per-allele Python loop in calibrate's hot path. Rows with no values
        inside the bin range are invalid and raise instead of fabricating an
        empty CDF.

        Parameters
        ----------
        values_2d : torch.Tensor of shape (n_distributions, n_values).
            Stays on whatever device it's on; histogram bucketing happens
            there.
        bin_edges_1d : torch.Tensor of shape (n_edges,), monotonically
            increasing. Same device as values_2d.

        Returns
        -------
        list of HistogramPercentRankTransform
            One transform per input distribution.

        Numerically equivalent to the per-row ``numpy.histogram`` path
        (matching to ≤1e-12, not bit-for-bit -- division/cumsum ordering on
        CUDA drifts in the last ULPs, far below bin resolution): same bin
        assignment (right-open intervals, last bin inclusive), same CDF
        normalization (% out of in-range count), and an identical ``cdf``
        array layout (length n_bins+3, sentinels at [0]=[1]=0, [-1]=100,
        cumsum in [2:-1]).
        """
        import torch
        assert values_2d.dim() == 2, values_2d.shape
        assert bin_edges_1d.dim() == 1, bin_edges_1d.shape
        assert values_2d.device == bin_edges_1d.device
        n_dist, n_values = values_2d.shape
        n_edges = int(bin_edges_1d.numel())
        n_bins = n_edges - 1
        assert n_bins > 0
        assert n_values > 0

        # numpy.histogram semantics: bins are half-open ``[edges[k],
        # edges[k+1])`` *except* the last bin which is closed
        # ``[edges[-2], edges[-1]]``. Values strictly outside the bin
        # range are dropped (not counted).
        #
        # torch.bucketize with right=True returns the first index k such
        # that edges[k] > value:
        #   value < edges[0]                  -> 0
        #   value in [edges[k-1], edges[k])   -> k     (1..n_edges-1)
        #   value == edges[-1]                -> n_edges (no edge > value)
        #   value > edges[-1]                 -> n_edges
        # The "last bin closed" rule means value == edges[-1] is in the
        # last bin; we recover that by an explicit equality mask. Values
        # below first edge or strictly above last edge get a weight of 0.
        indices = torch.bucketize(values_2d, bin_edges_1d, right=True)
        bin_idx = (indices - 1).clamp(min=0, max=n_bins - 1)
        in_range_interior = (indices >= 1) & (indices <= n_bins)
        last_edge_match = (values_2d == bin_edges_1d[-1])
        weights = (in_range_interior | last_edge_match).long()

        # In-place scatter_add fills hist[a, bin_idx[a, p]] += weight[a, p]
        # vectorized across both axes.
        hist = torch.zeros(n_dist, n_bins, dtype=torch.long, device=values_2d.device)
        hist.scatter_add_(1, bin_idx, weights)

        totals = hist.sum(dim=1, keepdim=True)
        zero_total = totals == 0
        if bool(zero_total.any().item()):
            rows = torch.nonzero(zero_total.flatten(), as_tuple=False).flatten()
            raise ValueError(
                "Cannot fit PercentRankTransform for row(s) with no values "
                "inside the bin range: %s" % rows.cpu().numpy().tolist()
            )

        math_dtype = (
            torch.float32 if values_2d.device.type == "mps" else torch.float64
        )
        totals = totals.to(math_dtype)
        cumsum = torch.cumsum(hist.to(math_dtype) * 100.0 / totals, dim=1)

        cumsum_cpu = cumsum.cpu().numpy()
        bin_edges_cpu = bin_edges_1d.cpu().numpy()

        transforms = []
        for i in range(n_dist):
            t = cls()
            cdf = numpy.empty(n_bins + 3, dtype=numpy.float64)
            cdf[0] = 0.0
            cdf[1] = 0.0
            cdf[-1] = 100.0
            cdf[2:-1] = cumsum_cpu[i]
            t.cdf = cdf
            t.bin_edges = bin_edges_cpu
            transforms.append(t)
        return transforms

    def transform(self, values, survival=False):
        """
        Return percent ranks (range [0, 100]) for the given values.

        Parameters
        ----------
        values : sequence of float
            Raw scores. Input NaNs become output NaNs.
        survival : bool, default False
            False returns the historical CDF lookup. True returns 100 minus
            that lookup, retaining the historical upper-tail behavior.

        Returns
        -------
        numpy.ndarray
            Percentiles using the saved histogram, without interpolation.
        """
        assert self.cdf is not None
        assert self.bin_edges is not None
        indices = numpy.searchsorted(self.bin_edges, values)
        result = self.cdf[indices]
        assert len(result) == len(values)

        # NaNs in input become NaNs in output
        result[numpy.isnan(values)] = numpy.nan

        result = numpy.minimum(result, 100.0)
        return 100.0 - result if survival else result

    def to_dict(self):
        """Serialize without the NaN sentinels used in the historical CSV index."""
        assert self.cdf is not None
        assert self.bin_edges is not None
        return dict(format="histogram-cdf-v1", cdf=self.cdf.tolist(),
                    bin_edges=self.bin_edges.tolist())

    @classmethod
    def from_dict(cls, values):
        """Restore a versioned histogram transform."""
        if values.get("format") != "histogram-cdf-v1":
            raise ValueError("Unsupported histogram-percentile format")
        result = cls()
        result.cdf = numpy.asarray(values["cdf"], dtype=float)
        result.bin_edges = numpy.asarray(values["bin_edges"], dtype=float)
        if (result.bin_edges.ndim != 1 or result.cdf.ndim != 1 or
                len(result.bin_edges) < 2 or
                len(result.cdf) != len(result.bin_edges) + 2 or
                not numpy.isfinite(result.cdf).all() or
                numpy.isnan(result.bin_edges).any() or
                numpy.any(numpy.diff(result.bin_edges) < 0) or
                numpy.any(numpy.diff(result.cdf) < -1e-10)):
            raise ValueError("Invalid histogram percentile arrays")
        return result

    def to_series(self):
        """
        Serialize the fit to a pandas.Series.

        The index on the series gives the bin edges and the values give the CDF.

        Returns
        -------
        pandas.Series

        """
        assert self.cdf is not None
        assert self.bin_edges is not None
        return pandas.Series(
            self.cdf, index=[numpy.nan] + list(self.bin_edges) + [numpy.nan])

    @staticmethod
    def from_series(series):
        """
        Deserialize a histogram transform from a pandas.Series, as returned
        by `to_series()`.

        Parameters
        ----------
        series : pandas.Series

        Returns
        -------
        HistogramPercentRankTransform

        """
        result = HistogramPercentRankTransform()
        result.cdf = series.values
        result.bin_edges = series.index.values[1:-1]
        return result
