using System;
using System.Collections.Generic;
using System.IO;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.ExecutionGraph.Node.Ensemble
{
    /// <summary>
    /// Piecewise linear embeddings of numeric columns
    /// https://arxiv.org/abs/2203.05556 (Gorishniy, Rubachev, Babenko: On Embeddings for Numerical Features in Tabular Deep
    /// Learning), in the form TabM uses - "version B" of the authors' rtdl_num_embeddings package.
    ///
    /// A column with bins (edges e_0 &lt; e_1 &lt; ... &lt; e_B) becomes EmbeddingSize values. The value's place in bin t is
    /// (value - e_t) / (e_t+1 - e_t), held between 0 and 1 - except that the first bin's place may go under 0 and the last
    /// bin's over 1 (a column with one bin: neither is held). So for a value inside the edges the places are 1 for the bins
    /// below its own, the share of its own bin below it, and 0 for the bins above. The embedding is
    ///   value x linear weight + linear bias + sum over the bins of place x the bin's weights
    /// with the weights and biases the column's own. The bins' weights start as zeros - the embedding starts as a linear one -
    /// and the linear part as draws between -1 / sqrt(embedding size) and +1 / sqrt(embedding size).
    /// A column without bins is passed on as it is. The edges are given (<see cref="PiecewiseLinearBins"/> makes them from the
    /// training values) and not trained. The errors handed to the learning context are sums over the rows.
    /// </summary>
    internal class PiecewiseLinearEmbeddings : NodeBase, IPiecewiseLinearEmbeddings, INodeWithParts
    {
        float[]?[] _bins;
        uint _embeddingSize, _outputSize;
        // per column: its first output; per embedded column (in the columns' order): the column, and its first row of the bins' weights
        int[] _firstOutput, _column, _firstBin;
        int _totalBins;
        TrainedMatrix _linearWeight, _linearBias, _binWeight;

        /// <summary>
        /// What a forward pass keeps for its backward pass: what the node was given (not the pass's own) and, for each embedded
        /// column's rows, the bin a value is in and its place there
        /// </summary>
        internal sealed class Pass(IMatrix<float> input, int[] bin, float[] place)
        {
            public IMatrix<float> Input { get; } = input;
            public int[] Bin { get; } = bin;
            public float[] Place { get; } = place;
        }

        class Backpropagation(PiecewiseLinearEmbeddings source, Pass pass) : SingleBackpropagationBase<PiecewiseLinearEmbeddings>(source)
        {
            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var isErrorNeeded = context is not Engine.Helper.TrainingGraphSequenceContext training || training.IsInputErrorNeeded(_source);
                var ret = _source.Backward(pass, errorSignal.GetMatrix(), context.LearningContext, context.GetLinearAlgebraProvider(), isErrorNeeded);
                return ret is null ? ExecutionGraph.Helper.GraphData.Null : errorSignal.ReplaceWith(ret);
            }
        }

#pragma warning disable 8618
        public PiecewiseLinearEmbeddings(GraphFactory factory, float[]?[] bins, uint embeddingSize, string? name = null) : base(name)
#pragma warning restore 8618
        {
            SetLayout(Checked(bins), embeddingSize);
            var lap = factory.LinearAlgebraProvider;
            var limit = 1f / MathF.Sqrt(embeddingSize);
            var size = (uint)_column!.Length * embeddingSize;
            SetParts(factory, EnsembleMath.Uniform(lap, 1, size, limit), EnsembleMath.Uniform(lap, 1, size, limit), lap.CreateMatrix((uint)_totalBins, embeddingSize, true));
        }

        // a copy of the edges, after checking them
        static float[]?[] Checked(float[]?[] bins)
        {
            var ret = new float[]?[bins.Length];
            for (var c = 0; c < bins.Length; c++) {
                if (bins[c] is not { } edges)
                    continue;
                if (edges.Length < 2)
                    throw new ArgumentException($"Column {c}: a column's bins need two edges or more");
                for (var t = 0; t < edges.Length; t++) {
                    if (!float.IsFinite(edges[t]) || (t > 0 && edges[t] <= edges[t - 1]))
                        throw new ArgumentException($"Column {c}: the bins' edges must be numbers in ascending order, no two the same");
                }
                ret[c] = (float[])edges.Clone();
            }
            return ret;
        }

        void SetLayout(float[]?[] bins, uint embeddingSize)
        {
            if (embeddingSize == 0)
                throw new ArgumentException("An embedding of no values");
            _bins = bins;
            _embeddingSize = embeddingSize;
            _firstOutput = new int[bins.Length];
            var columns = new List<int>();
            var firstBins = new List<int>();
            long outputs = 0;
            _totalBins = 0;
            for (var c = 0; c < bins.Length; c++) {
                _firstOutput[c] = (int)outputs;
                if (bins[c] is { } edges) {
                    columns.Add(c);
                    firstBins.Add(_totalBins);
                    _totalBins += edges.Length - 1;
                    outputs += embeddingSize;
                }
                else
                    ++outputs;
            }
            if (columns.Count == 0)
                throw new ArgumentException("No column has bins: there is nothing to embed");
            if (outputs > int.MaxValue)
                throw new ArgumentException($"{outputs} outgoing connections");
            _outputSize = (uint)outputs;
            _column = [.. columns];
            _firstBin = [.. firstBins];
        }

        void SetParts(GraphFactory factory, IMatrix<float> linearWeight, IMatrix<float> linearBias, IMatrix<float> binWeight)
        {
            _linearWeight = TransformerMath.Part(new TrainedMatrix(factory, linearWeight, true), this, "linearweight");
            _linearBias = TransformerMath.Part(new TrainedMatrix(factory, linearBias, false), this, "linearbias");
            _binWeight = TransformerMath.Part(new TrainedMatrix(factory, binWeight, true), this, "binweight");
        }

        public uint InputSize => (uint)_bins.Length;
        public uint OutputSize => _outputSize;
        public uint EmbeddingSize => _embeddingSize;
        public float[]?[] Bins => Checked(_bins);
        public IMatrix<float> LinearWeight => _linearWeight.Values;
        public IMatrix<float> LinearBias => _linearBias.Values;
        public IMatrix<float> BinWeight => _binWeight.Values;

        public uint[] FeatureSizes
        {
            get
            {
                var ret = new uint[_bins.Length];
                for (var c = 0; c < ret.Length; c++)
                    ret[c] = _bins[c] != null ? _embeddingSize : 1;
                return ret;
            }
        }

        public IEnumerable<NodeBase> Parts => [_linearWeight, _linearBias, _binWeight];

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _linearWeight?.Dispose();
                _linearBias?.Dispose();
                _binWeight?.Dispose();
            }
        }

        /// <summary>
        /// The bin a value is in - the last whose lower edge is not above it, the first for a value below every edge - and its place
        /// there: the share of the bin's width below the value (under 0 below the first edge, over 1 above the last), never an
        /// infinity for a value that is a number (<see cref="PiecewiseLinearBins.Place"/>)
        /// </summary>
        internal static (int Bin, float Place) Locate(float[] edges, float value)
        {
            var low = 0;
            var high = edges.Length - 2;
            while (low < high) {
                var middle = (low + high + 1) >> 1;
                if (edges[middle] <= value)
                    low = middle;
                else
                    high = middle - 1;
            }
            return (low, PiecewiseLinearBins.Place(value, edges[low], edges[low + 1]));
        }

        /// <summary>
        /// The forward pass: the embedded columns and the columns passed on, side by side in the columns' order, and (when
        /// <paramref name="keep"/>) what the backward pass needs
        /// </summary>
        internal (IMatrix<float> Output, Pass? Pass) Forward(IMatrix<float> input, LinearAlgebraProvider<float> lap, bool keep)
        {
            if (input.ColumnCount != _bins.Length)
                throw new ArgumentException($"Embeddings of {_bins.Length} columns were given rows of {input.ColumnCount}");
            var n = (int)input.RowCount;
            var d = (int)_embeddingSize;
            var embedded = _column.Length;
            var output = lap.CreateMatrix(input.RowCount, _outputSize, false);
            var x = TransformerMath.Read(input.Segment);
            var linearWeight = TransformerMath.Read(_linearWeight.Values.Segment);
            var linearBias = TransformerMath.Read(_linearBias.Values.Segment);
            var binWeight = TransformerMath.Read(_binWeight.Values.Segment);
            var y = EnsembleMath.Fresh(output.Segment, out var yCopy);

            // the columns passed on
            for (var c = 0; c < _bins.Length; c++) {
                if (_bins[c] == null)
                    x.Slice(c * n, n).CopyTo(y.Slice(_firstOutput[c] * n, n));
            }

            // the embedded columns, on a pass's own arrays when it is kept
            var allBins = keep ? new int[embedded * n] : new int[n];
            var allPlaces = keep ? new float[embedded * n] : new float[n];
            var below = new float[0];
            for (var e = 0; e < embedded; e++) {
                var c = _column[e];
                var edges = _bins[c]!;
                var binCount = edges.Length - 1;
                var values = x.Slice(c * n, n);
                var bin = allBins.AsSpan(keep ? e * n : 0, n);
                var place = allPlaces.AsSpan(keep ? e * n : 0, n);
                for (var i = 0; i < n; i++)
                    (bin[i], place[i]) = Locate(edges, values[i]);

                if (below.Length < binCount)
                    below = new float[binCount];
                for (var q = 0; q < d; q++) {
                    // the sum of the weights of the bins below each bin: what a value in that bin takes whole
                    var weights = binWeight.Slice(q * _totalBins + _firstBin[e], binCount);
                    var sum = 0f;
                    for (var t = 0; t < binCount; t++) {
                        below[t] = sum;
                        sum += weights[t];
                    }
                    var slope = linearWeight[e * d + q];
                    var bias = linearBias[e * d + q];
                    var into = y.Slice((_firstOutput[c] + q) * n, n);
                    for (var i = 0; i < n; i++)
                        into[i] = values[i] * slope + bias + below[bin[i]] + place[i] * weights[bin[i]];
                }
            }
            TransformerMath.Store(output.Segment, yCopy);
            return (output, keep ? new Pass(input, allBins, allPlaces) : null);
        }

        /// <summary>
        /// The backward pass: hands the errors of the linear part and of the bins' weights to the learning context (when there
        /// is one) and returns the error of the input (a new matrix), or null when it is not asked for. <paramref name="error"/>
        /// is read only.
        /// </summary>
        internal IMatrix<float>? Backward(Pass pass, IMatrix<float> error, ILearningContext? learningContext, LinearAlgebraProvider<float> lap, bool inputErrorNeeded)
        {
            var input = pass.Input;
            if (error.ColumnCount != _outputSize || error.RowCount != input.RowCount)
                throw new ArgumentException($"Embeddings that made {input.RowCount} x {_outputSize} were handed an error of {error.RowCount} x {error.ColumnCount}");
            var n = (int)input.RowCount;
            var d = (int)_embeddingSize;
            var embedded = _column.Length;

            var linearWeightError = lap.CreateMatrix(1, (uint)embedded * _embeddingSize, false);
            var linearBiasError = lap.CreateMatrix(1, (uint)embedded * _embeddingSize, false);
            var binWeightError = lap.CreateMatrix((uint)_totalBins, _embeddingSize, false);
            var ret = inputErrorNeeded ? lap.CreateMatrix(input.RowCount, input.ColumnCount, true) : null;

            var x = TransformerMath.Read(input.Segment);
            var err = TransformerMath.Read(error.Segment);
            var linearWeight = TransformerMath.Read(_linearWeight.Values.Segment);
            var binWeight = TransformerMath.Read(_binWeight.Values.Segment);
            var dLinearWeight = EnsembleMath.Fresh(linearWeightError.Segment, out var dLinearWeightCopy);
            var dLinearBias = EnsembleMath.Fresh(linearBiasError.Segment, out var dLinearBiasCopy);
            var dBinWeight = EnsembleMath.Fresh(binWeightError.Segment, out var dBinWeightCopy);
            float[]? dxCopy = null;
            var dx = ret != null ? EnsembleMath.Fresh(ret.Segment, out dxCopy) : default;

            if (ret != null) {
                for (var c = 0; c < _bins.Length; c++) {
                    if (_bins[c] == null)
                        err.Slice(_firstOutput[c] * n, n).CopyTo(dx.Slice(c * n, n));
                }
            }

            var whole = new float[0];
            var part = new float[0];
            var perWidth = new float[0];
            for (var e = 0; e < embedded; e++) {
                var c = _column[e];
                var edges = _bins[c]!;
                var binCount = edges.Length - 1;
                var values = x.Slice(c * n, n);
                var bin = pass.Bin.AsSpan(e * n, n);
                var place = pass.Place.AsSpan(e * n, n);
                if (whole.Length < binCount) {
                    whole = new float[binCount];
                    part = new float[binCount];
                    perWidth = new float[binCount];
                }
                for (var t = 0; t < binCount; t++)
                    perWidth[t] = PiecewiseLinearBins.PerWidth(edges[t], edges[t + 1]);

                for (var q = 0; q < d; q++) {
                    var from = err.Slice((_firstOutput[c] + q) * n, n);
                    dLinearWeight[e * d + q] = EnsembleMath.Dot(from, values);
                    dLinearBias[e * d + q] = EnsembleMath.Sum(from);

                    // a row's error goes whole to every bin below the row's own, and times the row's place to its own
                    Array.Clear(whole, 0, binCount);
                    Array.Clear(part, 0, binCount);
                    for (var i = 0; i < n; i++) {
                        whole[bin[i]] += from[i];
                        part[bin[i]] += place[i] * from[i];
                    }
                    var into = dBinWeight.Slice(q * _totalBins + _firstBin[e], binCount);
                    var above = 0f;
                    for (var t = binCount - 1; t >= 0; t--) {
                        into[t] = part[t] + above;
                        above += whole[t];
                    }

                    // the value's own slope: the linear weight, and its bin's weight over the bin's width
                    if (ret != null) {
                        var weights = binWeight.Slice(q * _totalBins + _firstBin[e], binCount);
                        var slope = linearWeight[e * d + q];
                        var to = dx.Slice(c * n, n);
                        for (var i = 0; i < n; i++)
                            to[i] += from[i] * (slope + weights[bin[i]] * perWidth[bin[i]]);
                    }
                }
            }
            TransformerMath.Store(linearWeightError.Segment, dLinearWeightCopy);
            TransformerMath.Store(linearBiasError.Segment, dLinearBiasCopy);
            TransformerMath.Store(binWeightError.Segment, dBinWeightCopy);
            if (ret != null)
                TransformerMath.Store(ret.Segment, dxCopy);

            if (learningContext != null) {
                learningContext.AddError(NodeErrorType.Weight, _linearWeight, linearWeightError);
                learningContext.AddError(NodeErrorType.Weight, _linearBias, linearBiasError);
                learningContext.AddError(NodeErrorType.Weight, _binWeight, binWeightError);
            }
            else {
                linearWeightError.Dispose();
                linearBiasError.Dispose();
                binWeightError.Dispose();
            }
            return ret;
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var (output, pass) = Forward(signal.GetMatrix(), context.GetLinearAlgebraProvider(), context.LearningContext != null);
            return (this, signal.ReplaceWith(output), pass == null ? null : () => new Backpropagation(this, pass));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("PLE", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_embeddingSize);
            writer.Write(_bins.Length);
            foreach (var edges in _bins) {
                writer.Write(edges?.Length ?? 0);
                if (edges != null) {
                    foreach (var edge in edges)
                        writer.Write(edge);
                }
            }
            _linearWeight.Values.WriteTo(writer);
            _linearBias.Values.WriteTo(writer);
            _binWeight.Values.WriteTo(writer);
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            // everything is read (and checked) before anything changes
            var lap = factory.LinearAlgebraProvider;
            var embeddingSize = (uint)reader.ReadInt32();
            var bins = new float[]?[reader.ReadInt32()];
            var embedded = 0;
            var totalBins = 0;
            for (var c = 0; c < bins.Length; c++) {
                var count = reader.ReadInt32();
                if (count == 0)
                    continue;
                var edges = bins[c] = new float[count];
                for (var t = 0; t < count; t++)
                    edges[t] = reader.ReadSingle();
                ++embedded;
                totalBins += count - 1;
            }
            bins = Checked(bins);
            var linearWeight = EnsembleMath.Read(factory, reader, 1, (uint)embedded * embeddingSize, "embedding's linear weight");
            var linearBias = EnsembleMath.Read(factory, reader, 1, (uint)embedded * embeddingSize, "embedding's linear bias");
            var binWeight = EnsembleMath.Read(factory, reader, (uint)totalBins, embeddingSize, "embedding's bin weights");

            // a node made from a saved graph has no matrices yet
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_linearWeight == null) {
                SetLayout(bins, embeddingSize);
                SetParts(factory, linearWeight.Create(lap), linearBias.Create(lap), binWeight.Create(lap));
                return;
            }

            // read into an existing node (LoadParameters): a checkpoint of another layout is refused and the node stays as it
            // was; the edges may differ (they are the checkpoint's from then on), the columns' bin counts may not
            if (embeddingSize != _embeddingSize || bins.Length != _bins.Length)
                throw new ArgumentException($"The checkpoint's embeddings are of {bins.Length} columns into {embeddingSize} values, this node's of {_bins.Length} into {_embeddingSize}: nothing was loaded");
            for (var c = 0; c < bins.Length; c++) {
                if ((bins[c]?.Length ?? 0) != (_bins[c]?.Length ?? 0))
                    throw new ArgumentException($"The checkpoint's column {c} has {(bins[c]?.Length ?? 1) - 1} bins, this node's {(_bins[c]?.Length ?? 1) - 1}: nothing was loaded");
            }
            _bins = bins;
            linearWeight.CopyTo(_linearWeight.Values);
            linearBias.CopyTo(_linearBias.Values);
            binWeight.CopyTo(_binWeight.Values);
        }
    }
}
