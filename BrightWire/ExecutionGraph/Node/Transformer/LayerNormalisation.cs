using System;
using System.IO;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Layer;

namespace BrightWire.ExecutionGraph.Node.Transformer
{
    /// <summary>
    /// Layer normalisation
    /// https://arxiv.org/abs/1607.06450
    ///
    /// Each ROW of the signal is brought to mean 0 and deviation 1 over its own values (the variance over the row's values, plus
    /// epsilon), then each column is scaled by a trained gain (1 at the start) and moved by a trained bias (0 at the start).
    /// Unlike batch normalisation a row's result does not depend on the other rows, and it is the same while training and after.
    /// The gain and the bias get the kind of optimiser a layer's bias gets: an optimiser object that is shared by every layer's
    /// weights (a regularisation, say) is not applied to them.
    /// A node of its own, and a part of <see cref="TransformerEncoder"/>.
    /// </summary>
    internal class LayerNormalisation : NodeBase, ILayerNormalisation
    {
        uint _size;
        float _epsilon;
        IMatrix<float> _gain, _bias;
        IGradientDescentOptimisation _gainUpdater, _biasUpdater;
        IDisposable[] _ownedOptimisers = [];
        // the rows the bias's last error was the mean of (GradientSquaredNorm)
        uint _biasRows;

        /// <summary>
        /// What a forward pass keeps for its backward pass: the rows as normalised (before gain and bias) and 1 / deviation of each row
        /// </summary>
        internal sealed class Pass(IMatrix<float> normalised, float[] inverseDeviation) : IDisposable
        {
            public IMatrix<float> Normalised { get; } = normalised;
            public float[] InverseDeviation { get; } = inverseDeviation;
            public void Dispose() => Normalised.Dispose();
        }

        class Backpropagation(LayerNormalisation source, Pass pass) : SingleBackpropagationBase<LayerNormalisation>(source)
        {
            protected override void DisposeMemory(bool isDisposing)
            {
                if (isDisposing)
                    pass.Dispose();
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var ret = _source.Backward(pass, errorSignal.GetMatrix(), context.LearningContext, context.GetLinearAlgebraProvider());
                return errorSignal.ReplaceWith(ret);
            }
        }

#pragma warning disable 8618
        public LayerNormalisation(GraphFactory factory, uint size, float epsilon, string? name = null) : base(name)
#pragma warning restore 8618
        {
            _size = size;
            _epsilon = epsilon;
            var lap = factory.LinearAlgebraProvider;
            _gain = lap.CreateMatrix(1, size, (_, _) => 1f);
            _bias = lap.CreateMatrix(1, size, true);
            CreateUpdaters(factory);
        }

        void CreateUpdaters(GraphFactory factory)
        {
            _gainUpdater = factory.CreateBiasUpdater(_gain, out var gainsOwn);
            _biasUpdater = factory.CreateBiasUpdater(_bias, out var biasOwn);
            _ownedOptimisers = [.. gainsOwn, .. biasOwn];
        }

        public uint Size => _size;
        public float Epsilon => _epsilon;
        public IMatrix<float> Gain => _gain;
        public IMatrix<float> Bias => _bias;

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _gain?.Dispose();
                _bias?.Dispose();
                FeedForward.DisposeOwned(ref _ownedOptimisers);
            }
        }

        /// <summary>
        /// The forward pass: the normalised rows times the gain plus the bias, and (when <paramref name="keep"/>) what the backward
        /// pass needs
        /// </summary>
        internal (IMatrix<float> Output, Pass? Pass) Normalise(IMatrix<float> input, LinearAlgebraProvider<float> lap, bool keep)
        {
            if (input.ColumnCount != _size)
                throw new ArgumentException($"Layer normalisation of {_size} values was given rows of {input.ColumnCount}");
            var n = (int)input.RowCount;
            var d = (int)_size;
            var output = lap.CreateMatrix(input.RowCount, _size, false);
            var normalised = lap.CreateMatrix(input.RowCount, _size, false);
            var inverseDeviation = new float[n];

            var x = TransformerMath.Read(input.Segment);
            var gain = TransformerMath.Read(_gain.Segment);
            var bias = TransformerMath.Read(_bias.Segment);
            var h = TransformerMath.Edit(normalised.Segment, out var hCopy);
            var y = TransformerMath.Edit(output.Segment, out var yCopy);

            // a pass is over a column - the rows' values side by side - so it runs on vectors (TransformerKernels)
            // each row's mean, column by column
            var mean = new float[n];
            for (var j = 0; j < d; j++)
                TransformerKernels.Add(x.Slice(j * n, n), mean);
            TransformerKernels.Divide(mean, d);

            // the values less their row's mean, and each row's sum of squares
            var squares = new float[n];
            for (var j = 0; j < d; j++)
                TransformerKernels.Centre(x.Slice(j * n, n), mean, h.Slice(j * n, n), squares);
            TransformerKernels.InverseDeviation(squares, d, _epsilon, inverseDeviation);

            for (var j = 0; j < d; j++)
                TransformerKernels.Normalise(h.Slice(j * n, n), inverseDeviation, gain[j], bias[j], y.Slice(j * n, n));
            TransformerMath.Store(normalised.Segment, hCopy);
            TransformerMath.Store(output.Segment, yCopy);

            if (keep)
                return (output, new Pass(normalised, inverseDeviation));
            normalised.Dispose();
            return (output, null);
        }

        /// <summary>
        /// The backward pass: hands the errors of the gain and the bias to the learning context (when there is one) and returns the
        /// error of the input, a new matrix. <paramref name="error"/> is read only.
        /// </summary>
        internal IMatrix<float> Backward(Pass pass, IMatrix<float> error, ILearningContext? learningContext, LinearAlgebraProvider<float> lap)
        {
            var n = (int)error.RowCount;
            var d = (int)_size;
            var ret = lap.CreateMatrix(error.RowCount, _size, false);
            var gainError = lap.CreateMatrix(1, _size, false);
            var biasError = lap.CreateMatrix(1, _size, false);

            var e = TransformerMath.Read(error.Segment);
            var h = TransformerMath.Read(pass.Normalised.Segment);
            var gain = TransformerMath.Read(_gain.Segment);
            var inverseDeviation = pass.InverseDeviation;
            var dx = TransformerMath.Edit(ret.Segment, out var dxCopy);
            var dGain = TransformerMath.Edit(gainError.Segment, out var gainCopy);
            var dBias = TransformerMath.Edit(biasError.Segment, out var biasCopy);

            // the error of the normalised values (the error times the gain), each row's mean of it and of it times the normalised
            // value; and the gain's and the bias's errors: a column's sum of error x normalised value, and its mean error (a
            // weight's error is a sum over the rows, a bias's their mean, as the feed forward layer's)
            var mean = new float[n];
            var meanTimesValue = new float[n];
            for (var j = 0; j < d; j++) {
                var (gainSum, biasSum) = TransformerKernels.BackwardColumn(e.Slice(j * n, n), h.Slice(j * n, n), gain[j], dx.Slice(j * n, n), mean, meanTimesValue);
                dGain[j] = (float)gainSum;
                dBias[j] = (float)(biasSum / n);
            }
            TransformerKernels.Divide(mean, d);
            TransformerKernels.Divide(meanTimesValue, d);

            // through the normalisation: (error - its row mean - normalised value x the row's mean of error x normalised value) / deviation
            for (var j = 0; j < d; j++)
                TransformerKernels.BackwardFinish(dx.Slice(j * n, n), h.Slice(j * n, n), inverseDeviation, mean, meanTimesValue);
            TransformerMath.Store(ret.Segment, dxCopy);
            TransformerMath.Store(gainError.Segment, gainCopy);
            TransformerMath.Store(biasError.Segment, biasCopy);

            if (learningContext != null) {
                _biasRows = (uint)n;
                learningContext.AddError(NodeErrorType.Weight, this, gainError);
                learningContext.AddError(NodeErrorType.Bias, this, biasError);
            }
            else {
                gainError.Dispose();
                biasError.Dispose();
            }
            return ret;
        }

        // gradient norm clipping measures a gradient as a sum over the rows (and then divides by the batch's rows). The gain's error
        // is that sum; the bias's is the rows' MEAN (Backward), so its length is the rows times the mean's
        public override double GradientSquaredNorm(NodeErrorType type, ITensor<float> error)
        {
            var ret = base.GradientSquaredNorm(type, error);
            return type == NodeErrorType.Bias ? ret * _biasRows * _biasRows : ret;
        }

        public override void ApplyError(NodeErrorType type, ITensor<float> delta, ILearningContext context)
        {
            if (type == NodeErrorType.Weight)
                _gainUpdater.Update(_gain, (IMatrix<float>)delta, context);
            else if (type == NodeErrorType.Bias)
                _biasUpdater.Update(_bias, (IMatrix<float>)delta, context);
            else
                throw new NotImplementedException();
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var (output, pass) = Normalise(signal.GetMatrix(), context.GetLinearAlgebraProvider(), context.LearningContext != null);
            return (this, signal.ReplaceWith(output), pass == null ? null : () => new Backpropagation(this, pass));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("LN", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_size);
            writer.Write(_epsilon);
            _gain.WriteTo(writer);
            _bias.WriteTo(writer);
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            // everything is read before anything changes
            var lap = factory.LinearAlgebraProvider;
            var size = (uint)reader.ReadInt32();
            var epsilon = reader.ReadSingle();
            var gain = factory.Context.ReadMatrixFrom(reader);
            var bias = factory.Context.ReadMatrixFrom(reader);
            if (gain.RowCount != 1 || gain.ColumnCount != size || bias.RowCount != 1 || bias.ColumnCount != size)
                throw new InvalidDataException($"A layer normalisation of {size} with a gain of {gain.RowCount} x {gain.ColumnCount} and a bias of {bias.RowCount} x {bias.ColumnCount}");

            // a node made from a saved graph has no matrices and no optimisers yet
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_gain == null) {
                _size = size;
                _epsilon = epsilon;
                _gain = gain.Create(lap);
                _bias = bias.Create(lap);
                CreateUpdaters(factory);
            }
            else {
                // read into an existing node (LoadParameters): a checkpoint of another size is refused and the node stays as it was
                CheckFits(size);
                _epsilon = epsilon;
                gain.CopyTo(_gain);
                bias.CopyTo(_bias);
            }
        }

        void CheckFits(uint size)
        {
            if (size != _size)
                throw new ArgumentException($"The checkpoint's layer normalisation is of {size} values, this node's of {_size}: nothing was loaded");
        }

        /// <summary>
        /// Throws unless <paramref name="saved"/> (a node read from a checkpoint) has this node's size; changes nothing
        /// </summary>
        internal void CheckFits(LayerNormalisation saved) => CheckFits(saved._size);

        /// <summary>
        /// This node takes the values of <paramref name="saved"/> (after <see cref="CheckFits(LayerNormalisation)"/>); it keeps its own
        /// matrices and optimisers
        /// </summary>
        internal void TakeFrom(LayerNormalisation saved)
        {
            _epsilon = saved._epsilon;
            saved._gain.Segment.CopyTo(_gain.Segment);
            saved._bias.Segment.CopyTo(_bias.Segment);
        }
    }
}
