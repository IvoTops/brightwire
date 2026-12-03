using System;
using System.IO;
using System.Linq;
using BrightData;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Node.Filter;
using BrightWire.Helper;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// Drop out scales the values it keeps by 1 / (share kept), so the signal's expected size does not change
    /// </summary>
    public class DropOutScalingTests : CpuBase
    {
        readonly GraphFactory _factory;

        public DropOutScalingTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        [Theory]
        [InlineData(0.25f)]
        [InlineData(0.4f)]
        [InlineData(0.8f)]
        public void KeptValuesAreScaledByTheShareKept(float drop)
        {
            const uint size = 100;
            var node = _factory.CreateDropOut(drop);
            var context = new TestingContext(_cpu);
            var input = _cpu.CreateMatrix(size, size, (_, _) => 1f);
            node.Forward(input.AsGraphData(), context);

            var output = context.Forward.First();
            var values = output.Item1.Data.GetMatrix().Segment.ToNewArray();

            // ones come out as 0 or 1 / the share kept - 1 / (1 - drop) but for the share's rounding to 65536ths
            var kept = DropOut.Threshold(drop).Kept;
            kept.Should().BeApproximately(1f / (1f - drop), 1e-4f);
            values.Should().OnlyContain(v => v == 0f || v == kept);

            // the share dropped is the one asked for, and the mean stays 1 (10,000 values)
            values.Count(v => v == 0f).Should().BeCloseTo((int)(drop * size * size), 300);
            values.Average().Should().BeApproximately(1f, 0.08f);

            // the error signal passes back through the same filter
            var backward = output.Item2.Backward(input.Clone().AsGraphData(), context, [node]).ToList();
            backward.First().Signal.GetMatrix().Segment.ToNewArray().Should().Equal(values);
        }

        [Fact]
        public void FullDropOutGivesZeroesAndNeverAsksTheSampler()
        {
            const uint size = 100;

            // two contexts from the same seed, set up alike: only the first runs a forward and a backward pass
            using var first = new BrightDataContext(null, 0);
            using var second = new BrightDataContext(null, 0);
            var node = new GraphFactory(first.LinearAlgebraProvider).CreateDropOut(1f);
            new GraphFactory(second.LinearAlgebraProvider).CreateDropOut(1f);

            var lap = first.LinearAlgebraProvider;
            var context = new TestingContext(lap);
            var input = lap.CreateMatrix(size, size, (i, j) => 1f + i + j);
            node.Forward(input.AsGraphData(), context);

            // every value is dropped: zero, not 1 / (1 - 1)
            var output = context.Forward.First();
            output.Item1.Data.GetMatrix().Segment.ToNewArray().Should().OnlyContain(v => v == 0f);

            // and so is the error signal on its way back
            var backward = output.Item2.Backward(input.Clone().AsGraphData(), context, [node]).ToList();
            backward.First().Signal.GetMatrix().Segment.ToNewArray().Should().OnlyContain(v => v == 0f);

            // the context's random numbers were not touched (the mask is drawn from BufferedRNG, and not at all at 1)
            first.NextRandomFloat().Should().Be(second.NextRandomFloat());
        }

        [Theory]
        [InlineData(1)]
        [InlineData(4)]
        public void TheMaskIsRightOnAnyNumberOfThreads(int threads)
        {
            // 160,000 values: five turns of the workers' 32,768
            const uint size = 400;
            const float drop = 0.3f;
            _cpu.MaxDegreeOfParallelism = threads;
            var node = _factory.CreateDropOut(drop);
            var context = new TestingContext(_cpu);
            var input = _cpu.CreateMatrix(size, size, (_, _) => 1f);
            node.Forward(input.AsGraphData(), context);
            var values = context.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray();

            var kept = DropOut.Threshold(drop).Kept;
            kept.Should().BeApproximately(1f / (1f - drop), 1e-4f);
            values.Should().OnlyContain(v => v == 0f || v == kept);
            // the share dropped within 5 standard deviations (0.0011 of 160,000 values)
            ((double)values.Count(v => v == 0f) / values.Length).Should().BeApproximately(drop, 0.006);
            values.Average().Should().BeApproximately(1f, 0.01f);
            // every turn drew, none left as the matrix was made: a quarter or more of each turn's values dropped (the last turn has 28,928)
            for (var turn = 0; turn < 5; turn++) {
                var part = values.Skip(turn * 32768).Take(32768).ToArray();
                part.Count(v => v == 0f).Should().BeGreaterThan(part.Length / 4);
            }
        }

        [Fact]
        public void TwoPassesDrawTwoMasks()
        {
            const uint size = 100;
            var node = _factory.CreateDropOut(0.5f);
            var input = _cpu.CreateMatrix(size, size, (_, _) => 1f);
            var first = new TestingContext(_cpu);
            var second = new TestingContext(_cpu);
            node.Forward(input.AsGraphData(), first);
            node.Forward(input.AsGraphData(), second);
            first.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray()
                .Should().NotEqual(second.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray());
        }

        // random numbers with the threshold's edges among them: one under it, it, and the ends of the range
        static ushort[] EdgeNumbers(Random random, int length, int under) => Enumerable.Range(0, length).Select(i => (i % 5) switch {
            0 => (ushort)(under - 1),
            1 => (ushort)under,
            2 => (ushort)0,
            3 => ushort.MaxValue,
            _ => (ushort)random.Next(65536)
        }).ToArray();

        [Theory]
        [InlineData(1)]
        [InlineData(6554)]
        [InlineData(32768)]
        [InlineData(65535)]
        public void TheVectorLoopGivesThePlainLoopsMask(int under)
        {
            var random = new Random(under);
            foreach (var length in new[] { 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1000 }) {
                var numbers = EdgeNumbers(random, length, under);
                var mask = new float[length];
                DropOut.FillTurn(mask, numbers, (ushort)under, 1.25f);
                mask.Should().Equal(numbers.Select(n => n < under ? 0f : 1.25f));
            }
        }

        [Theory]
        [InlineData(1)]
        [InlineData(6554)]
        [InlineData(32768)]
        [InlineData(65535)]
        public void TheOnePassGivesTheMaskTimesTheInputAndItsBackwardTheMaskTimesTheError(int under)
        {
            var random = new Random(under + 1);
            const float kept = 1.25f;
            foreach (var length in new[] { 0, 1, 7, 8, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 1000, 1007 }) {
                var numbers = EdgeNumbers(random, length, under);
                var input = Enumerable.Range(0, length).Select(i => i % 7 == 0 ? 0f : 4f * random.NextSingle() - 2f).ToArray();
                var error = Enumerable.Range(0, length).Select(_ => 4f * random.NextSingle() - 2f).ToArray();

                // the two passes it replaces: the mask, then the input times it
                var mask = new float[length];
                DropOut.FillTurn(mask, numbers, (ushort)under, kept);

                var output = new float[length];
                var dropped = new ushort[(length + 15) / 16 + 1];
                Array.Fill(dropped, (ushort)0xA5A5);   // what the bits held before: overwritten
                DropOut.ApplyTurn(input, output, numbers, (ushort)under, kept, dropped);
                output.Should().Equal(input.Select((x, i) => x * mask[i]), $"forward, {length} values");
                for (var i = 0; i < length; i++)
                    (((dropped[i >> 4] >> (i & 15)) & 1) != 0).Should().Be(numbers[i] < under, $"bit {i} of {length}");

                var back = new float[length];
                DropOut.MaskTurn(error, back, dropped, kept);
                back.Should().Equal(error.Select((e, i) => e * mask[i]), $"backward, {length} values");
            }
        }

        [Theory]
        [InlineData(1)]
        [InlineData(4)]
        public void TheOnePassIsTheMaskOfFillMaskOnAnyNumberOfThreads(int threads)
        {
            // 100,003 values: four whole turns of 32,768 and a part; everything dropped and nothing dropped too
            const int count = 100_003;
            var random = new Random(5);
            var input = Enumerable.Range(0, count).Select(_ => 2f * random.NextSingle() - 1f).ToArray();
            foreach (var drop in new[] { 0f, 0.3f, 1f }) {
                var output = new float[count + 2];
                var dropped = new ushort[(count + 15) / 16];
                var kept = DropOut.Apply(input, 0, output, 1, count, drop, threads, dropped);
                kept.Should().Be(DropOut.Threshold(drop).Kept);
                output[0].Should().Be(0f);
                output[^1].Should().Be(0f);
                var droppedCount = 0;
                for (var i = 0; i < count; i++) {
                    var isDropped = ((dropped[i >> 4] >> (i & 15)) & 1) != 0;
                    if (isDropped) droppedCount++;
                    output[i + 1].Should().Be(input[i] * (isDropped ? 0f : kept));
                }
                ((double)droppedCount / count).Should().BeApproximately(drop, 0.01);
            }
        }

        [Fact]
        public void TheGeneratorHandsOutRandomNumbersInBulk()
        {
            var generator = new BufferedRNG(64);
            generator.GetRandomUShorts(0).Length.Should().Be(0);
            // 20 of the buffer's 32, then 20 more: not enough left, so the buffer is filled anew for them
            var first = generator.GetRandomUShorts(20).ToArray();
            var second = generator.GetRandomUShorts(20).ToArray();
            first.Should().HaveCount(20);
            second.Should().HaveCount(20).And.NotEqual(first);
            FluentActions.Invoking(() => generator.GetRandomUShorts(33)).Should().Throw<ArgumentOutOfRangeException>();
            FluentActions.Invoking(() => generator.GetRandomUShorts(-1)).Should().Throw<ArgumentOutOfRangeException>();

            // spread over the range: 100,000 numbers in turns of the whole buffer
            var many = new BufferedRNG(2000);
            var values = Enumerable.Range(0, 100).SelectMany(_ => many.GetRandomUShorts(1000).ToArray()).Select(v => (int)v).ToArray();
            ((double)values.Sum(v => (long)v) / values.Length).Should().BeApproximately(32767.5, 400);
            values.Count(v => v >= 32768).Should().BeCloseTo(50_000, 800);
        }

        [Fact]
        public void TheGeneratorDrawsEveryNumberAlikeAcrossItsBuffers()
        {
            // a buffer of one number: filled anew for every draw
            var generator = new BufferedRNG(2);
            var values = Enumerable.Range(0, 100_000).Select(_ => (int)generator.GetRandomUShort()).ToArray();
            // the mean of 0 .. 65535 is 32767.5, a standard deviation of 60 for 100,000 draws
            ((double)values.Sum(v => (long)v) / values.Length).Should().BeApproximately(32767.5, 400);
            values.Min().Should().BeLessThan(100);
            values.Max().Should().BeGreaterThan(65435);
            // half of them in the upper half, within 5 standard deviations
            values.Count(v => v >= 32768).Should().BeCloseTo(50_000, 800);

            // two generators draw two sequences: there is no seed
            var one = new BufferedRNG();
            var two = new BufferedRNG();
            Enumerable.Range(0, 100).Select(_ => one.GetRandomUShort()).Should().NotEqual(Enumerable.Range(0, 100).Select(_ => two.GetRandomUShort()));

            FluentActions.Invoking(() => new BufferedRNG(0)).Should().Throw<ArgumentOutOfRangeException>();
            FluentActions.Invoking(() => new BufferedRNG(5)).Should().Throw<ArgumentOutOfRangeException>();
        }

        [Fact]
        public void ARateThatIsReadReplacesTheSampler()
        {
            const uint size = 100;
            var node = _factory.CreateDropOut(0.25f);

            // the node reads the state of one made with another rate
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, true))
                _factory.CreateDropOut(0.75f).WriteTo(writer);
            stream.Position = 0;
            using (var reader = new BinaryReader(stream))
                node.ReadFrom(_factory, reader);

            var context = new TestingContext(_cpu);
            var input = _cpu.CreateMatrix(size, size, (_, _) => 1f);
            node.Forward(input.AsGraphData(), context);
            var values = context.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray();

            // dropped at the rate read (three in four, of 10,000 values), kept values scaled for it (x 4), and the mean still 1
            values.Should().OnlyContain(v => v == 0f || Math.Abs(v - 4f) < 1e-5f);
            values.Count(v => v == 0f).Should().BeCloseTo(7500, 300);
            values.Average().Should().BeApproximately(1f, 0.08f);
        }

        [Fact]
        public void ASeededGeneratorDrawsTheNumbersOfItsSeedAndStream()
        {
            static ushort[] Draw(BufferedRNG generator) => Enumerable.Range(0, 5).SelectMany(_ => generator.GetRandomUShorts(300).ToArray()).ToArray();

            var one = new BufferedRNG(42UL, 4096);
            one.IsSeeded.Should().BeTrue();
            new BufferedRNG(4096).IsSeeded.Should().BeFalse();
            var first = Draw(one);
            Draw(new BufferedRNG(42UL, 4096)).Should().Equal(first, "the same seed, the same numbers");
            Draw(new BufferedRNG(43UL, 4096)).Should().NotEqual(first);
            var otherStream = new BufferedRNG(4096);
            otherStream.Reseed(42UL, 1);
            otherStream.IsSeeded.Should().BeTrue();
            Draw(otherStream).Should().NotEqual(first, "another stream of the same seed");
            // Reseed starts the stream again, the numbers left in the buffer dropped
            one.GetRandomUShort();
            one.Reseed(42UL);
            Draw(one).Should().Equal(first);

            // spread over the range: 100,000 numbers, their mean 32767.5 and half of them in the upper half (5 standard deviations)
            foreach (var generator in new[] { new BufferedRNG(7UL, 4000), new BufferedRNG(4000) }) {
                var values = Enumerable.Range(0, 100).SelectMany(_ => generator.GetRandomUShorts(1000).ToArray()).ToArray();
                values.Average(v => (double)v).Should().BeApproximately(32767.5, 400);
                values.Count(v => v >= 32768).Should().BeCloseTo(50_000, 800);
            }
            FluentActions.Invoking(() => new BufferedRNG(4000).GetRandomUShorts(2001)).Should().Throw<ArgumentOutOfRangeException>();
        }

        [Theory]
        [InlineData(0.3f)]
        [InlineData(0.999f)]
        public void ASeedGivesTheSameMaskOnAnyNumberOfThreads(float drop)
        {
            // 100,003 values: four whole turns of 32,768 and a part
            const int count = 100_003;
            var input = Enumerable.Range(0, count).Select(i => 1f + i % 13).ToArray();
            (float[] Output, ushort[] Dropped) Run(int threads, ulong? seed)
            {
                var output = new float[count];
                var dropped = new ushort[(count + 15) / 16];
                DropOut.Apply(input, 0, output, 0, count, drop, threads, dropped, seed);
                return (output, dropped);
            }

            var one = Run(1, 42);
            foreach (var threads in new[] { 2, 4, 8 }) {
                var many = Run(threads, 42);
                many.Dropped.Should().Equal(one.Dropped, $"{threads} threads");
                many.Output.Should().Equal(one.Output, $"{threads} threads");
            }
            Run(4, 43).Dropped.Should().NotEqual(one.Dropped, "another seed");
            Run(4, null).Dropped.Should().NotEqual(one.Dropped, "no seed: the operating system's numbers");

            // the mask FillMask makes from the seed is the one the one pass applied
            var mask = new float[count];
            DropOut.FillMask(mask, 0, count, drop, 4, 42);
            for (var i = 0; i < count; i++)
                one.Output[i].Should().Be(input[i] * mask[i]);
        }

        [Fact]
        public void ADropOutLayerInASeededContextDropsTheSameValuesOnAnyNumberOfThreads()
        {
            // 90,000 values: three turns
            static float[] Pass(int? seed, int threads)
            {
                using var context = new BrightDataContext(null, seed);
                var lap = context.LinearAlgebraProvider;
                lap.MaxDegreeOfParallelism = threads;
                var node = new GraphFactory(lap).CreateDropOut(0.5f);
                var testing = new TestingContext(lap);
                node.Forward(lap.CreateMatrix(300, 300, (i, j) => 1f + i + j).AsGraphData(), testing);
                return testing.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray();
            }

            Pass(7, 1).Should().Equal(Pass(7, 4));
            Pass(7, 4).Should().NotEqual(Pass(8, 4));
            Pass(null, 4).Should().NotEqual(Pass(null, 4), "a context without a seed is not the same twice");
        }

        [Theory]
        [InlineData(0.3f)]
        [InlineData(0.999f)]
        [InlineData(0.99999f)]
        public void TheKeptFactorIsOneOverTheShareActuallyKept(float drop)
        {
            var (under, kept) = DropOut.Threshold(drop);
            under.Should().BeGreaterThan(0).And.BeLessThan(65536);
            float.IsFinite(kept).Should().BeTrue();
            // a value's expected factor - the share kept times the kept factor - is 1 (with 1 / (1 - drop) it was 1.53 at 0.99999)
            ((double)kept * (65536 - under) / 65536.0).Should().BeApproximately(1.0, 1e-6);

            // either side of the threshold, with numbers set by hand
            var numbers = new[] { (ushort)0, (ushort)(under - 1), (ushort)under, ushort.MaxValue };
            var mask = new float[4];
            DropOut.FillTurn(mask, numbers, (ushort)under, kept);
            mask.Should().Equal(0f, 0f, kept, kept);
            var output = new float[4];
            var dropped = new ushort[1];
            DropOut.ApplyTurn([2f, 2f, 2f, 2f], output, numbers, (ushort)under, kept, dropped);
            output.Should().Equal(0f, 0f, kept * 2f, kept * 2f);
            dropped[0].Should().Be(0b0011);
        }

        [Fact]
        public void ARateRoundsToEverythingOrNothingDroppedOnlyAtItsEnds()
        {
            DropOut.Threshold(1f).Should().Be((65536, 0f));
            DropOut.Threshold(1.5f).Should().Be((65536, 0f));
            DropOut.Threshold(float.NaN).Should().Be((65536, 0f));
            DropOut.Threshold(0.999999f).Should().Be((65536, 0f), "within half of one in 65536 of 1 rounds to everything dropped");
            DropOut.Threshold(0f).Should().Be((0, 1f));
            DropOut.Threshold(-0.5f).Should().Be((0, 1f));
            DropOut.Threshold(1e-6f).Should().Be((0, 1f), "under half of one in 65536 rounds to nothing dropped");
        }
    }
}
