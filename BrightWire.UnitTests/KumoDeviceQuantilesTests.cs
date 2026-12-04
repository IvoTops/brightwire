using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.Cuda;
using BrightData.UnitTests.Helper;
using BrightWire.Kumo;
using Xunit;

namespace BrightWire.UnitTests;

public class KumoDeviceQuantilesTests
{
    // KumoScaling.NormalQuantile (AS241) against the inverse normal to 16 digits (R's qnorm, which is AS241 as well), in all
    // three of its regions: |p - 0.5| <= 0.425, the near tails and the far tails
    [Theory]
    [InlineData(0.5, 0.0)]
    [InlineData(0.8, 0.8416212335729143)]
    [InlineData(0.1, -1.2815515655446004)]
    [InlineData(0.975, 1.959963984540054)]
    [InlineData(0.999, 3.090232306167813)]
    [InlineData(1e-10, -6.361340902404056)]
    [InlineData(1e-20, -9.262340089798408)]
    public void NormalQuantileIsExact(double p, double expected)
    {
        var actual = KumoScaling.NormalQuantile(p);
        Assert.InRange(Math.Abs(actual - expected), 0, 4e-16 * Math.Max(1, Math.Abs(expected)));
        // symmetric where 1 - p keeps p's digits (1 - 1e-20 is 1)
        if (p >= 1e-3) Assert.Equal(-actual, KumoScaling.NormalQuantile(1 - p), 14);
    }

    // KumoScaling.Ndtr (Cephes) against the normal CDF to 16 digits (R's pnorm), in the erf range, the near and the far erfc
    // ranges and the underflow
    [Theory]
    [InlineData(0.0, 0.5)]
    [InlineData(0.5, 0.6914624612740131)]
    [InlineData(-0.3, 0.38208857781104733)]
    [InlineData(-1.0, 0.15865525393145705)]
    [InlineData(1.96, 0.9750021048517795)]
    [InlineData(-5.0, 2.866515718791939e-07)]
    [InlineData(-10.0, 7.619853024160527e-24)]
    [InlineData(-20.0, 2.7536241186062337e-89)]
    [InlineData(-40.0, 0.0)]
    public void NdtrIsExact(double z, double expected)
    {
        var actual = KumoScaling.Ndtr(z);
        // Cephes' erfc takes exp(-x^2) of a rounded x^2, which costs about x^2 ulps far out (z -20: x^2 200, 3e-14); a rank map
        // never goes beyond about -5.6 (probabilities from 1 / 2N, N 10 million)
        Assert.InRange(Math.Abs(actual - expected), 0, (Math.Abs(z) > 10 ? 1e-13 : 2e-14) * Math.Abs(expected));
    }

    // the inverse and the CDF round trip; a rank map over more than 8,192 distinct values spaces its knots with Ndtr
    [Fact]
    public void NdtrAndNormalQuantileRoundTripAndKnotsAreSpaced()
    {
        // above 0 the CDF is 1 - tail, which keeps fewer of the tail's digits the further out (at 5, 1 - 2.9e-7)
        for (double z = -8; z <= 5; z += 0.01)
            Assert.InRange(Math.Abs(KumoScaling.NormalQuantile(KumoScaling.Ndtr(z)) - z), 0, z > 0 ? 1e-9 : 1e-11);
        var random = new Random(4);
        var values = Enumerable.Range(0, 20_000).Select(_ => random.NextDouble() * 10 - 5).ToArray();
        var mapped = KumoScaling.Transform(values, values.Length, 3);
        Assert.All(mapped, x => Assert.True(double.IsFinite(x)));
        var order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).Select(i => mapped[i]).ToArray();
        for (int i = 1; i < order.Length; i++) Assert.True(order[i] >= order[i - 1]);
    }

    // KumoTablePredictor.PredictQuantilesAsync on CUDA: the feature maps, the quantile sorts and the trimmed mean on the device
    // against the host code on the same provider (DeviceQuantilesEnabled false). Every map kind is in it: 8 estimators give each
    // of the 4 methods twice (and a trim of 1), a constant column the constant power map, an all-missing column the scale-only map,
    // repeated values ties and exact knots for the rank map; 1,500 query rows run over a 1,024-row batch.
    [CudaFact]
    public async Task DeviceQuantilesMatchTheHostCode()
    {
        using var context = new BrightDataContext(null, 0);
        context.UseCuda(Path.Combine(AppContext.BaseDirectory, "cuda", "brightwire.ptx"));
        var random = new Random(3);
        const int features = 6;
        float Cell(int c) => c switch {
            0 => random.Next(10) == 0 ? float.NaN : random.NextSingle() * 4 - 2,
            1 => random.Next(5),                                      // ties
            2 => 7f,                                                  // constant
            3 => float.NaN,                                           // never seen
            4 => MathF.Exp(random.NextSingle() * 6) - 30,            // skewed, for the power map
            _ => random.Next(20) == 0 ? 1e6f : random.NextSingle()    // an outlier now and then
        };
        var builder = context.CreateTableBuilder();
        for (int c = 0; c < features; c++) builder.CreateColumn(BrightDataType.Float, "f" + c);
        builder.CreateColumn(BrightDataType.Double, "y").MetaData.SetTarget(true);
        for (int r = 0; r < 300; r++) {
            var row = new object[features + 1];
            for (int c = 0; c < features; c++) row[c] = Cell(c);
            row[^1] = random.NextDouble() * 10 - 3;
            builder.AddRow(row);
        }
        using var train = await builder.BuildInMemory();
        var query = context.CreateTableBuilder();
        for (int c = 0; c < features; c++) query.CreateColumn(BrightDataType.Float, "f" + c);
        for (int r = 0; r < 1500; r++) {
            var row = new object[features];
            for (int c = 0; c < features; c++) row[c] = Cell(c);
            if (r % 7 == 0) row[r % features] = r % 2 == 0 ? 1e9f : -1e9f;    // beyond every knot and bound
            query.AddRow(row);
        }
        using var test = await query.BuildInMemory();

        var model = KumoTabularSmall.Create(context.LinearAlgebraProvider, classifier: false, seed: 1);
        using var fit = await model.FitAsync(train, estimators: 8, seed: 5);
        var device = await fit.PredictQuantilesAsync(test);
        Assert.True(fit.LastQuantilesOnDevice);
        fit.DeviceQuantilesEnabled = false;
        var host = await fit.PredictQuantilesAsync(test);
        Assert.False(fit.LastQuantilesOnDevice);

        Assert.Equal(host.Length, device.Length);
        int different = 0;
        double worst = 0;
        for (int r = 0; r < host.Length; r++)
            for (int q = 0; q < host[r].Length; q++)
                if (host[r][q] != device[r][q]) {
                    different++;
                    worst = Math.Max(worst, Math.Abs(host[r][q] - device[r][q]) / Math.Max(1, Math.Abs(host[r][q])));
                }
        Assert.True(different == 0, $"{different:N0} of {host.Length * 999:N0} quantiles differ, by at most {worst:G3} relative");
    }
}
