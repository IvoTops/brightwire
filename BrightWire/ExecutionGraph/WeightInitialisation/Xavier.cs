using System;
using System.Collections.Generic;
using BrightData;
using BrightData.LinearAlgebra;

namespace BrightWire.ExecutionGraph.WeightInitialisation
{
    /// <summary>
    /// Xavier (Glorot) weight initialisation: uniform between -limit and +limit, limit = sqrt(parameter / (inputs + outputs)).
    /// With the default parameter 6 the weights' variance is 2 / (inputs + outputs)
    /// http://andyljones.tumblr.com/post/110998971763/an-explanation-of-xavier-initialization
    /// </summary>
    internal class Xavier(LinearAlgebraProvider<float> lap, float parameter = 6) : IWeightInitialisation
    {
        readonly float _parameter = MathF.Sqrt(parameter);
        readonly Dictionary<(uint, uint), IContinuousDistribution<float>> _distributionTable = [];

        public IVector<float> CreateBias(uint size)
        {
            return lap.CreateVector(size, true);
        }

        public IMatrix<float> CreateWeight(uint rows, uint columns)
        {
            return lap.CreateMatrix(rows, columns, (_, _) => GetWeight(rows, columns));
        }

        public float GetWeight(uint inputSize, uint outputSize)
        {
            var key = (inputSize, outputSize);
            if (!_distributionTable.TryGetValue(key, out var distribution)) {
                // sqrt(parameter) / sqrt(inputs + outputs), and both signs: dividing by (inputs + outputs) itself made the weights
                // sqrt(inputs + outputs) times too small, and drawing from 0 upwards made them all positive
                var limit = _parameter / MathF.Sqrt(inputSize + outputSize);
                _distributionTable.Add(key, distribution = lap.Context.CreateContinuousDistribution<float>(-limit, limit));
            }
            return distribution.Sample();
        }
    }
}
