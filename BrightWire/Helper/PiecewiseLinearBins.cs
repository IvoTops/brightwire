using System;
using System.Collections.Generic;

namespace BrightWire
{
    /// <summary>
    /// The bin edges of a numeric column for piecewise linear embeddings (GraphFactory.CreatePiecewiseLinearEmbeddings), made from
    /// the column's TRAINING values as the rtdl_num_embeddings package's compute_bins makes them (https://arxiv.org/abs/2203.05556,
    /// section 3.2.1): the values' quantiles at 0, 1 / bins, 2 / bins ... 1 - so bins of about as many training rows each, from the
    /// lowest value to the highest - with the quantiles that fall together counted once.
    /// </summary>
    public static class PiecewiseLinearBins
    {
        /// <summary>
        /// The edges of up to <paramref name="bins"/> bins of <paramref name="values"/>, ascending. Values that are not numbers
        /// are left out. Null when the values hold fewer than two different numbers: such a column has no bins.
        /// </summary>
        /// <param name="values">The column's training values, in any order (not changed)</param>
        /// <param name="bins">The number of bins asked for (the package's default: 48); fewer come back when quantiles fall together</param>
        public static float[]? FromQuantiles(ReadOnlySpan<float> values, int bins = 48)
        {
            if (bins < 1)
                throw new ArgumentException("One bin or more");
            var sorted = new float[values.Length];
            var count = 0;
            foreach (var value in values) {
                if (float.IsFinite(value))
                    sorted[count++] = value;
            }
            if (count < 2)
                return null;
            Array.Sort(sorted, 0, count);

            var edges = new List<float>(bins + 1);
            for (var k = 0; k <= bins; k++) {
                // the quantile between the two values around its place, as torch.quantile's default (linear) does
                var at = (double)k / bins * (count - 1);
                var below = (int)Math.Floor(at);
                var above = Math.Min(count - 1, below + 1);
                var edge = (float)(sorted[below] + (at - below) * ((double)sorted[above] - sorted[below]));
                if (edges.Count == 0 || edge > edges[^1])
                    edges.Add(edge);
            }
            return edges.Count < 2 ? null : [.. edges];
        }

        /// <summary>
        /// A value's place in the bin from <paramref name="low"/> to <paramref name="high"/>: (value - low) / (high - low), the
        /// share of the bin's width below the value (under 0 for a value below the bin, over 1 for one above it). Where float32
        /// cannot hold a step of that - a bin narrower than about 3e-39 wide, edges or a value near the largest number - it is
        /// worked out in double precision and held within the largest float, so a value that is a number never gives an infinity
        /// or (times a weight of 0) something that is not a number. In every other case the result is the float32 expression's.
        /// </summary>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        public static float Place(float value, float low, float high)
        {
            var width = high - low;
            var place = (value - low) / width;
            if ((float.IsFinite(place) && float.IsFinite(width)) || !float.IsFinite(value))
                return place;
            return (float)Math.Clamp(((double)value - low) / ((double)high - low), -float.MaxValue, float.MaxValue);
        }

        /// <summary>
        /// 1 / (high - low), the slope of <see cref="Place"/> by the value, held within the largest float as Place is
        /// </summary>
        public static float PerWidth(float low, float high)
        {
            var width = high - low;
            var perWidth = 1f / width;
            if (float.IsFinite(perWidth) && float.IsFinite(width))
                return perWidth;
            return (float)Math.Min(1.0 / ((double)high - low), float.MaxValue);
        }
    }
}
