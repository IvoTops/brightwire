using System;
using System.IO;
using BrightData;

namespace BrightWire.ExecutionGraph.Node.Layer
{
    /// <summary>
    /// Feed forward neural network
    /// https://en.wikipedia.org/wiki/Feedforward_neural_network
    /// </summary>
    internal class FeedForward(uint inputSize, uint outputSize, IVector<float> bias, IMatrix<float> weight, IGradientDescentOptimisation updater, IGradientDescentOptimisation biasUpdater, IDisposable[] ownedOptimisers, string? name = null)
        : NodeBase(name), IFeedForward
    {
        IGradientDescentOptimisation _updater = updater;
        IGradientDescentOptimisation _biasUpdater = biasUpdater;
        IDisposable[] _ownedOptimisers = ownedOptimisers;

        protected class Backpropagation(FeedForward source, IMatrix<float> input) : SingleBackpropagationBase<FeedForward>(source)
        {
            protected override void DisposeMemory(bool isDisposing)
            {
                //_input.Dispose();
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var es = errorSignal.GetMatrix();

                // work out the next error signal - unless the caller set SkipInputError and nothing can use it (the first layer of a
                // network: nothing before it back-propagates). That product is the batch times the layer's whole input
                var isErrorNeeded = context is not Engine.Helper.TrainingGraphSequenceContext training || training.IsInputErrorNeeded(_source);
                var ret = isErrorNeeded ? es.TransposeAndMultiply(_source.Weight) : null;

                // calculate the update to the weights
                var weightUpdate = input.TransposeThisAndMultiply(es);

                // store the updates
                var learningContext = context.LearningContext!;
                learningContext.AddError(NodeErrorType.Bias, _source, es);
                learningContext.AddError(NodeErrorType.Weight, _source, weightUpdate);

                return ret is null ? ExecutionGraph.Helper.GraphData.Null : errorSignal.ReplaceWith(ret);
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

            // the optimisers that were made for this layer's weights and bias go with the layer, with what they hold (one matrix for
            // RMSProp, two for Adam): the outer ones and those inside them, which the outer ones do not dispose. An object that every
            // layer shares (Use(IGradientDescentOptimisation)) is not among them. Once only: a second Dispose finds none
            if (isDisposing)
                DisposeOwned(ref _ownedOptimisers);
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

        // the bias's error is handed over as the rows' error signal: its gradient is the columns' sums (UpdateBias)
        public override double GradientSquaredNorm(NodeErrorType type, ITensor<float> error) => type == NodeErrorType.Bias ? ColumnSumsSquaredNorm(error) : base.GradientSquaredNorm(type, error);

        public void UpdateWeights(IMatrix<float> delta, ILearningContext context)
        {
            _updater.Update(Weight, delta, context);
            //if(!Weight.IsEntirelyFinite())
            //    Debugger.Break();
        }

        /// <summary>
        /// Creates the optimiser of a bias vector: the same kind the weights get (momentum, Adam...) with its own state, sized as a 1 x n matrix
        /// </summary>
        internal static IGradientDescentOptimisation CreateBiasUpdater(GraphFactory factory, IVector<float> bias, out IDisposable[] layersOwn)
        {
            using var template = bias.Reshape(1, null);
            return factory.CreateBiasUpdater(template, out layersOwn);
        }

        /// <summary>
        /// Disposes the optimisers a layer owns and leaves it owning none (a node made from a saved graph has no list before its state
        /// is read). Every one of them is disposed, also when one throws: what was thrown is passed on after the last one - as it was
        /// thrown when it is the only failure, together in an AggregateException otherwise.
        /// </summary>
        internal static void DisposeOwned(ref IDisposable[] owned)
        {
            var optimisers = owned;
            owned = [];
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (optimisers == null)
                return;

            System.Collections.Generic.List<Exception>? failures = null;
            foreach (var optimiser in optimisers) {
                try {
                    optimiser.Dispose();
                }
                catch (Exception ex) {
                    (failures ??= []).Add(ex);
                }
            }
            if (failures is [var only])
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(only).Throw();
            if (failures != null)
                throw new AggregateException(failures);
        }

        /// <summary>
        /// Adds optimisers to those a layer owns
        /// </summary>
        internal static void AddOwned(ref IDisposable[] owned, IDisposable[] made)
        {
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            owned = owned == null ? made : [.. owned, .. made];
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
            // everything is read before anything changes
            var lap = factory.LinearAlgebraProvider;
            var inputSize = (uint)reader.ReadInt32();
            var outputSize = (uint)reader.ReadInt32();
            var bias = factory.Context.LoadReadOnlyVectorFrom(reader);
            var weight = factory.Context.ReadMatrixFrom(reader);

            // read into an existing layer (LoadParameters): a checkpoint of other shapes is refused and the layer stays as it was
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (Weight != null && (inputSize != InputSize || outputSize != OutputSize || bias.Size != Bias.Size || weight.RowCount != Weight.RowCount || weight.ColumnCount != Weight.ColumnCount))
                throw new ArgumentException($"The checkpoint's feed forward layer is {inputSize} -> {outputSize} (weight {weight.RowCount} x {weight.ColumnCount}, bias {bias.Size}), this layer {InputSize} -> {OutputSize} (weight {Weight.RowCount} x {Weight.ColumnCount}, bias {Bias.Size}): nothing was loaded");
            InputSize = inputSize;
            OutputSize = outputSize;

            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (Bias == null)
                Bias = bias.Create(lap);
            else
                bias.CopyTo(Bias);

            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (Weight == null)
                Weight = weight.Create(lap);
            else
                weight.CopyTo(Weight);

            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_updater == null) {
                _updater = factory.CreateWeightUpdater(Weight, out var weightsOwn);
                AddOwned(ref _ownedOptimisers, weightsOwn);
            }
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_biasUpdater == null) {
                _biasUpdater = CreateBiasUpdater(factory, Bias, out var biasOwn);
                AddOwned(ref _ownedOptimisers, biasOwn);
            }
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
