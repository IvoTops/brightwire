using System;
using System.Collections.Generic;
using System.IO;
using BrightData;

namespace BrightWire.ExecutionGraph.Node.Layer
{
    /// <summary>
    /// A feed forward layer with tied weights (from a previous feed forward layer)
    /// </summary>
    internal class TiedFeedForward(IFeedForward layer, IVector<float> bias, IGradientDescentOptimisation biasUpdater, IDisposable[] ownedOptimisers, string? name = null)
        : NodeBase(name)
    {
        IGradientDescentOptimisation _biasUpdater = biasUpdater;
        IDisposable[] _ownedOptimisers = ownedOptimisers;

        class Backpropagation(TiedFeedForward source, IMatrix<float> input) : SingleBackpropagationBase<TiedFeedForward>(source)
        {
            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var es = errorSignal.GetMatrix();

                // work out the next error signal
                var ret = es.Multiply(_source._layer.Weight);

                // calculate the update to the weights
                var weightUpdate = input.TransposeThisAndMultiply(es).Transpose();

                // store the updates
                var learningContext = context.LearningContext!;
                learningContext.AddError(NodeErrorType.Bias, _source, es);
                learningContext.AddError(NodeErrorType.Weight, _source, weightUpdate);

                return errorSignal.ReplaceWith(ret);
            }
        }
        IFeedForward _layer = layer;
        IVector<float> _bias = bias;
        string _layerId = layer.Id;

        protected override void DisposeInternal(bool isDisposing)
        {
            // the optimisers that were made for this layer's bias go with the layer, with what they hold (one matrix for RMSProp, two
            // for Adam): the outer one and the one inside it, which the outer one does not dispose. An optimiser object that layers
            // share is never handed to a bias. Once only: a second Dispose finds none
            if (isDisposing)
                FeedForward.DisposeOwned(ref _ownedOptimisers);
        }

        public override void ApplyError(NodeErrorType type, ITensor<float> delta, ILearningContext context)
        {
            if (type == NodeErrorType.Bias)
                UpdateBias((IMatrix<float>)delta, context);
            else if (type == NodeErrorType.Weight)
                _layer.UpdateWeights((IMatrix<float>)delta, context);
            else {
                throw new NotImplementedException();
            }
        }

        // the bias's error is handed over as the rows' error signal: its gradient is the columns' sums (UpdateBias)
        public override double GradientSquaredNorm(NodeErrorType type, ITensor<float> error) => type == NodeErrorType.Bias ? ColumnSumsSquaredNorm(error) : base.GradientSquaredNorm(type, error);

        public void UpdateBias(IMatrix<float> delta, ILearningContext context)
        {
            // as the feed forward layer does it: the batch's mean error of each output (the sums divided by the batch's rows, not by the
            // number of outputs), applied through the bias's own optimiser rather than by plain gradient descent
            using var columnSums = delta.ColumnSums();
            columnSums.MultiplyInPlace(1f / delta.RowCount);
            using var biasDelta = columnSums.Reshape(1, null);
            using var bias = _bias.Reshape(1, null);
            _biasUpdater.Update(bias, biasDelta, context);
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var input = signal.GetMatrix();

            // feed forward
            var output = input.TransposeAndMultiply(_layer.Weight);
            output.AddToEachRow(_bias.Segment);

            // set output
            return (this, signal.ReplaceWith(output), () => new Backpropagation(this, input));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("TFF", WriteData(WriteTo));
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            var lap = factory.LinearAlgebraProvider;
            _layerId = reader.ReadString();

            var bias = factory.Context.LoadReadOnlyVectorFrom(reader);
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_bias == null)
                _bias = bias.Create(lap);
            else
                bias.CopyTo(_bias);

            // a node made from a saved graph has no optimiser yet
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_biasUpdater == null) {
                _biasUpdater = FeedForward.CreateBiasUpdater(factory, _bias, out var biasOwn);
                FeedForward.AddOwned(ref _ownedOptimisers, biasOwn);
            }
        }

        public override void OnDeserialise(IReadOnlyDictionary<string, NodeBase> graph)
        {
            _layer = (IFeedForward)graph[_layerId];
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write(_layerId);
            _bias.WriteTo(writer);
        }
    }
}
