using System;
using System.IO;
using BrightData;

namespace BrightWire.ExecutionGraph.GradientDescent
{
    /// <summary>
    /// Adam gradient descent
    /// https://en.wikipedia.org/wiki/Stochastic_gradient_descent#Adam
    /// </summary>
    internal class Adam(float decay, float decay2, IMatrix<float> cache, IMatrix<float> cache2, IGradientDescentOptimisation updater)
        : RmsProp(decay, cache, updater)
    {
        float _decay2 = decay2;
        IMatrix<float> _cache2 = cache2;
        long _step;

        public override void Dispose()
        {
            _cache2.Dispose();
            base.Dispose();
        }

        public override void Update(IMatrix<float> source, IMatrix<float> delta, ILearningContext context)
        {
            // the bias correction's t counts this optimiser's own updates (one per mini batch), as its two averages do - not epochs,
            // which stay at 1 for a whole pass over the data
            var t = ++_step;

            using var deltaSquared = delta.PointwiseMultiply(delta);
            _cache.AddInPlace(delta, _decayRate, 1 - _decayRate);
            _cache2.AddInPlace(deltaSquared, _decay2, 1 - _decay2);

            using var mb = _cache.Multiply(1f / (1f - MathF.Pow(_decayRate, t)));
            using var vb = _cache2.Multiply(1f / (1f - MathF.Pow(_decay2, t)));
            using var vbSqrt = vb.Sqrt();

            // mb is this update's own and not read again: where its values are an array (the CPU providers, whose in-place divide
            // is a true one) the quotient is written into it instead of into one more matrix. On device memory (CUDA) an in-place
            // divide makes the quotient and copies it back, so the quotient is handed on as it is
            if (mb.Segment.GetUnderlyingArray().Array != null) {
                mb.PointwiseDivideInPlace(vbSqrt);
                _updater.Update(source, mb, context);
            }
            else {
                using var quotient = mb.PointwiseDivide(vbSqrt);
                _updater.Update(source, quotient, context);
            }
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            base.ReadFrom(factory, reader);

            _decay2 = reader.ReadSingle();
            var rows = (uint)reader.ReadInt32();
            var columns = (uint)reader.ReadInt32();
            _cache2 = factory.LinearAlgebraProvider.CreateMatrix(rows, columns, true);

            // both averages start again from zero, so the update count does too
            _step = 0;
        }

        public override void WriteTo(BinaryWriter writer)
        {
            base.WriteTo(writer);
            writer.Write(_decay2);
            writer.Write(_cache2.RowCount);
            writer.Write(_cache2.ColumnCount);
        }
    }
}
