using System;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// Adam's bias correction counts the optimiser's own updates. The epoch stays at 1 in every test, as it does through a first pass
    /// over the data
    /// </summary>
    public class AdamTests : CpuBase
    {
        const float LearningRate = 0.1f;
        readonly GraphFactory _factory;

        public AdamTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        [Fact]
        public void ConstantGradientGivesEqualSteps()
        {
            _factory.CurrentPropertySet.Use(_factory.Adam());
            using var weight = _cpu.CreateMatrix(2, 2, true);
            using var updater = _factory.CreateWeightUpdater(weight);
            using var gradient = _cpu.CreateMatrix(2, 2, (i, j) => (i == j ? 0.5f : -0.5f) * (j + 1));
            var context = new MockLearningContext { LearningRate = LearningRate, CurrentEpoch = 1 };

            // corrected, both averages of a constant gradient are the gradient itself: every step is the learning rate in its direction
            const int steps = 5;
            for (var i = 0; i < steps; i++)
                updater.Update(weight, gradient, context);

            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++)
                    weight[i, j].Should().BeApproximately((i == j ? 1f : -1f) * steps * LearningRate, 1e-3f);
        }

        [Fact]
        public void AnUpdateIsItsFormulaBitForBit()
        {
            // 37 x 9 values (not whole vectors), three updates with different gradients, against the formula written out with a
            // matrix of its own for every step
            const float decay = 0.9f, decay2 = 0.99f;
            const uint rows = 37, columns = 9;
            _factory.CurrentPropertySet.Use(_factory.Adam(decay, decay2));
            var random = new Random(5);
            using var weight = _cpu.CreateMatrix(rows, columns, (_, _) => random.NextSingle() - 0.5f);
            using var expected = weight.Clone();
            using var updater = _factory.CreateWeightUpdater(weight);
            var context = new MockLearningContext { LearningRate = LearningRate, CurrentEpoch = 1 };

            using var average = _cpu.CreateMatrix(rows, columns, true);
            using var averageOfSquares = _cpu.CreateMatrix(rows, columns, true);
            for (var t = 1; t <= 3; t++) {
                using var gradient = _cpu.CreateMatrix(rows, columns, (_, _) => 4f * random.NextSingle() - 2f);
                updater.Update(weight, gradient, context);

                using var squared = gradient.PointwiseMultiply(gradient);
                average.AddInPlace(gradient, decay, 1 - decay);
                averageOfSquares.AddInPlace(squared, decay2, 1 - decay2);
                using var corrected = average.Multiply(1f / (1f - MathF.Pow(decay, t)));
                using var correctedSquares = averageOfSquares.Multiply(1f / (1f - MathF.Pow(decay2, t)));
                using var root = correctedSquares.Sqrt();
                using var step = corrected.PointwiseDivide(root);
                expected.AddInPlace(step, 1f, LearningRate);

                var actualBits = Array.ConvertAll(weight.Segment.ToNewArray(), BitConverter.SingleToInt32Bits);
                var expectedBits = Array.ConvertAll(expected.Segment.ToNewArray(), BitConverter.SingleToInt32Bits);
                actualBits.Should().Equal(expectedBits);
            }
        }

        [Fact]
        public void SecondStepIsCorrectedForTwoUpdates()
        {
            const float decay = 0.9f, decay2 = 0.99f, g1 = 1f, g2 = 3f;
            _factory.CurrentPropertySet.Use(_factory.Adam(decay, decay2));
            using var weight = _cpu.CreateMatrix(1, 1, true);
            using var updater = _factory.CreateWeightUpdater(weight);
            var context = new MockLearningContext { LearningRate = LearningRate, CurrentEpoch = 1 };

            using var first = _cpu.CreateMatrix(1, 1, (_, _) => g1);
            using var second = _cpu.CreateMatrix(1, 1, (_, _) => g2);
            updater.Update(weight, first, context);
            updater.Update(weight, second, context);

            // the averages after two updates, each divided by 1 - decay^2
            var m = (decay * (1 - decay) * g1 + (1 - decay) * g2) / (1 - Math.Pow(decay, 2));
            var v = (decay2 * (1 - decay2) * g1 * g1 + (1 - decay2) * g2 * g2) / (1 - Math.Pow(decay2, 2));
            var expected = LearningRate * (1 + m / Math.Sqrt(v));
            weight[0, 0].Should().BeApproximately((float)expected, 1e-4f);
        }
    }
}
