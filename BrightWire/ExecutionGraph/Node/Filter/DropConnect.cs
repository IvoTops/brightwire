using System;
using BrightWire.ExecutionGraph.Node.Layer;
using System.IO;
using BrightData;
using BrightData.Helper;

namespace BrightWire.ExecutionGraph.Node.Filter
{
    /// <summary>
    /// Drop connect (inverted) regularisation
    /// http://cs.nyu.edu/~wanli/dropc/
    /// </summary>
    internal class DropConnect : FeedForward
    {
        new class Backpropagation(DropConnect source, IMatrix<float> input, IMatrix<float> filter, IMatrix<float> filteredWeights)
            : SingleBackpropagationBase<DropConnect>(source)
        {
            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var es = errorSignal.GetMatrix();

                // work out the next error signal against the filtered weights
                var ret = es.TransposeAndMultiply(filteredWeights);

                // calculate the update to the weights and filter out the dropped connections
                var weightUpdate = input.TransposeThisAndMultiply(es).PointwiseMultiply(filter);

                // store the updates
                var learningContext = context.LearningContext!;
                learningContext.AddError(NodeErrorType.Bias, _source, es);
                learningContext.AddError(NodeErrorType.Weight, _source, weightUpdate);

                return errorSignal.ReplaceWith(ret);
            }
        }
        float _dropOutPercentage;
        INonNegativeDiscreteDistribution? _probabilityToDrop;

        public DropConnect(BrightDataContext context, float dropOutPercentage, uint inputSize, uint outputSize, IVector<float> bias, IMatrix<float> weight, IGradientDescentOptimisation updater, IGradientDescentOptimisation biasUpdater, IDisposable[] ownedOptimisers, string? name = null)
            : base(inputSize, outputSize, bias, weight, updater, biasUpdater, ownedOptimisers, name)
        {
            _dropOutPercentage = dropOutPercentage;
            _probabilityToDrop = context.CreateBernoulliDistribution(_dropOutPercentage);
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            if (context.LearningContext != null) {
                var lap = context.GetLinearAlgebraProvider();
                var input = signal;
                var inputMatrix = input.GetMatrix();
                Func<uint, uint, float> sample;
                if (Math<float>.IsZero(_dropOutPercentage))
                    sample = (_, _) => 1f;
                else if (_dropOutPercentage >= 1f) {
                    // every connection is dropped, without asking the sampler: there is no share kept to scale by (1 / 0 is infinity),
                    // and the sampler keeps a connection once in a great while even at a rate of 1
                    sample = (_, _) => 0f;
                }
                else {
                    // the connections kept are scaled by 1 / (share kept), so the layer's expected output is the same with and without
                    // drop connect
                    var kept = 1f / (1f - _dropOutPercentage);
                    sample = (_, _) => _probabilityToDrop!.Sample() == 1 ? 0f : kept;
                }
                var filter = lap.CreateMatrix(Weight.RowCount, Weight.ColumnCount, sample);
                var filteredWeights = Weight.PointwiseMultiply(filter);
                var output = FeedForwardInternal(inputMatrix, filteredWeights);
                return (this, input.ReplaceWith(output), () => new Backpropagation(this, inputMatrix, filter, filteredWeights));
            }
            return base.ForwardSingleStep(signal, channel, context, source);
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("DC", WriteData(WriteTo));
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            base.ReadFrom(factory, reader);
            _dropOutPercentage = reader.ReadSingle();

            // the sampler is made anew for the rate read: one kept from before would go on dropping at the old rate while the
            // connections kept are scaled for the new one
            _probabilityToDrop = factory.Context.CreateBernoulliDistribution(_dropOutPercentage);
        }

        public override void WriteTo(BinaryWriter writer)
        {
            base.WriteTo(writer);
            writer.Write(_dropOutPercentage);
        }
    }
}
