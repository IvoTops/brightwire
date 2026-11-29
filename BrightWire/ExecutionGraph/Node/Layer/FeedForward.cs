using System;
using System.IO;
using BrightData;

namespace BrightWire.ExecutionGraph.Node.Layer
{
    /// <summary>
    /// Feed forward neural network
    /// https://en.wikipedia.org/wiki/Feedforward_neural_network
    /// </summary>
    internal class FeedForward(uint inputSize, uint outputSize, IVector<float> bias, IMatrix<float> weight, IGradientDescentOptimisation updater, IGradientDescentOptimisation biasUpdater, string? name = null)
        : NodeBase(name), IFeedForward
    {
        IGradientDescentOptimisation _updater = updater;
        IGradientDescentOptimisation _biasUpdater = biasUpdater;

        protected class Backpropagation(FeedForward source, IMatrix<float> input) : SingleBackpropagationBase<FeedForward>(source)
        {
            protected override void DisposeMemory(bool isDisposing)
            {
                //_input.Dispose();
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var es = errorSignal.GetMatrix();

                // work out the next error signal
                var ret = es.TransposeAndMultiply(_source.Weight);

                // calculate the update to the weights
                var weightUpdate = input.TransposeThisAndMultiply(es);

                // store the updates
                var learningContext = context.LearningContext!;
                learningContext.AddError(NodeErrorType.Bias, _source, es);
                learningContext.AddError(NodeErrorType.Weight, _source, weightUpdate);

                return errorSignal.ReplaceWith(ret);
            }
        }

        public IVector<float> Bias { get; private set; } = bias;
        public IMatrix<float> Weight { get; private set; } = weight;
        public uint InputSize { get; private set; } = inputSize;
        public uint OutputSize { get; private set; } = outputSize;

        protected override void DisposeInternal(bool isDisposing)
        {
            Bias.Dispose();
            Weight.Dispose();
        }

        public override void ApplyError(NodeErrorType type, ITensor<float> delta, ILearningContext context)
        {
            if(type == NodeErrorType.Bias)
                UpdateBias((IMatrix<float>)delta, context);
            else if (type == NodeErrorType.Weight)
                UpdateWeights((IMatrix<float>)delta, context);
            else
                throw new NotImplementedException();
        }

        public void UpdateWeights(IMatrix<float> delta, ILearningContext context)
        {
            _updater.Update(Weight, delta, context);
            //if(!Weight.IsEntirelyFinite())
            //    Debugger.Break();
        }

        /// <summary>
        /// Creates the optimiser of a bias vector: the same kind the weights get (momentum, Adam...) with its own state, sized as a 1 x n matrix
        /// </summary>
        internal static IGradientDescentOptimisation CreateBiasUpdater(GraphFactory factory, IVector<float> bias)
        {
            using var template = bias.Reshape(1, null);
            return factory.CreateBiasUpdater(template);
        }

        public void UpdateBias(IMatrix<float> delta, ILearningContext context)
        {
            // the batch's mean error of each output, applied through the bias's own optimiser (as the weights' updates are) rather than
            // by plain gradient descent: beside an adaptive optimiser's weight steps a plain step leaves the bias all but standing still.
            // The optimisers work on matrices, so both the mean error and the bias go in as 1 x n views on their own memory
            using var columnSums = delta.ColumnSums();
            columnSums.MultiplyInPlace(1f / delta.RowCount);
            using var biasDelta = columnSums.Reshape(1, null);
            using var bias = Bias.Reshape(1, null);
            _biasUpdater.Update(bias, biasDelta, context);
        }

        protected IMatrix<float> FeedForwardInternal(IMatrix<float> input, IMatrix<float> weight)
        {
            var output = input.Multiply(weight);
            output.AddToEachRow(Bias.Segment);
            return output;
        }

        public IMatrix<float> Forward(IMatrix<float> input) => FeedForwardInternal(input, Weight);

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var input = signal.GetMatrix();
            var output = FeedForwardInternal(input, Weight);
            //if(!output.IsEntirelyFinite())
            //    Debugger.Break();

            return (this, signal.ReplaceWith(output), () => new Backpropagation(this, input));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("FF", WriteData(WriteTo));
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            var lap = factory.LinearAlgebraProvider;
            InputSize = (uint)reader.ReadInt32();
            OutputSize = (uint)reader.ReadInt32();

            // read the bias parameters
            var bias = factory.Context.LoadReadOnlyVectorFrom(reader);
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (Bias == null)
                Bias = bias.Create(lap);
            else
                bias.CopyTo(Bias);

            // read the weight parameters
            var weight = factory.Context.ReadMatrixFrom(reader);
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (Weight == null)
                Weight = weight.Create(lap);
            else
                weight.CopyTo(Weight);

            // ReSharper disable once ConstantNullCoalescingCondition
            _updater ??= factory.CreateWeightUpdater(Weight);
            // ReSharper disable once ConstantNullCoalescingCondition
            _biasUpdater ??= CreateBiasUpdater(factory, Bias);
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)InputSize);
            writer.Write((int)OutputSize);
            Bias.WriteTo(writer);
            Weight.WriteTo(writer);
        }
    }
}
