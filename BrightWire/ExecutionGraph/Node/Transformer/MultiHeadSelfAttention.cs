using System;
using System.Collections.Generic;
using System.IO;
using BrightData;
using BrightData.Helper;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Layer;

namespace BrightWire.ExecutionGraph.Node.Transformer
{
    /// <summary>
    /// Multi-head scaled dot-product self-attention over the ROWS of the signal
    /// https://arxiv.org/abs/1706.03762
    ///
    /// The rows of the mini batch are the tokens that attend to each other: the positions of a sequence, the members of a set.
    /// Nothing tells a row its place among the rows, so the result of a row does not depend on the order of the others.
    ///   Q = X Wq + bq, K = X Wk + bk, V = X Wv + bv                   (rows x size each)
    ///   for each head, on its own size / heads columns of Q, K and V:
    ///     weights = softmax over a row of Q K' / sqrt(size / heads)   (rows x rows)
    ///     result  = weights V
    ///   output = [the heads' results side by side] Wo + bo
    /// The four projections are feed forward layers: their weights and biases are trained through the optimiser, initialised and
    /// saved as any feed forward layer's.
    /// UNIFORM attention (an ablation): every row attends to all rows alike, so each head's result is the mean of the rows'
    /// values - there are no queries and keys.
    /// A node of its own, and a part of <see cref="TransformerEncoder"/>.
    /// </summary>
    internal class MultiHeadSelfAttention : NodeBase, IMultiHeadSelfAttention, INodeWithParts
    {
        uint _size, _heads;
        bool _uniform;
        FeedForward? _query, _key;
        FeedForward _value, _output;

        /// <summary>
        /// What a forward pass keeps for its backward pass
        /// </summary>
        internal sealed class Pass(IMatrix<float> input, IMatrix<float> joined, IMatrix<float>[] queries, IMatrix<float>[] keys, IMatrix<float>[] values, IMatrix<float>[] weights) : IDisposable
        {
            /// <summary>What the node was given (not the pass's own)</summary>
            public IMatrix<float> Input { get; } = input;
            /// <summary>The heads' results side by side</summary>
            public IMatrix<float> Joined { get; } = joined;
            /// <summary>Each head's columns of Q, K and V</summary>
            public IMatrix<float>[] Queries { get; } = queries;
            public IMatrix<float>[] Keys { get; } = keys;
            public IMatrix<float>[] Values { get; } = values;
            /// <summary>Each head's attention weights, TRANSPOSED: column i holds the weights row i gives the rows</summary>
            public IMatrix<float>[] Weights { get; } = weights;

            public void Dispose()
            {
                Joined.Dispose();
                foreach (var list in new[] { Queries, Keys, Values, Weights }) {
                    foreach (var matrix in list)
                        matrix.Dispose();
                }
            }
        }

        class Backpropagation(MultiHeadSelfAttention source, Pass pass) : SingleBackpropagationBase<MultiHeadSelfAttention>(source)
        {
            protected override void DisposeMemory(bool isDisposing)
            {
                if (isDisposing)
                    pass.Dispose();
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var ret = _source.Backward(pass, errorSignal.GetMatrix(), context.LearningContext!, context.GetLinearAlgebraProvider());
                return errorSignal.ReplaceWith(ret);
            }
        }

#pragma warning disable 8618
        public MultiHeadSelfAttention(GraphFactory factory, uint size, uint heads, bool uniform, bool zeroOutput, string? name = null, string? id = null) : base(name, id)
#pragma warning restore 8618
        {
            if (heads == 0 || size % heads != 0)
                throw new ArgumentException($"The size ({size}) must be a multiple of the number of heads ({heads})");
            _size = size;
            _heads = heads;
            _uniform = uniform;
            // each projection's id and name follow from this node's (TransformerMath.Part)
            if (!uniform) {
                _query = TransformerMath.Part((FeedForward)factory.CreateFeedForward(size, size), this, "query");
                _key = TransformerMath.Part((FeedForward)factory.CreateFeedForward(size, size), this, "key");
            }
            _value = TransformerMath.Part((FeedForward)factory.CreateFeedForward(size, size), this, "value");
            _output = TransformerMath.Part((FeedForward)factory.CreateFeedForward(size, size), this, "output");

            // an output projection of zeros: the node starts by adding nothing (around a skip connection: by passing its input on)
            if (zeroOutput) {
                _output.Weight.Segment.Clear();
                _output.Bias.Segment.Clear();
            }
        }

        public uint Size => _size;
        public uint Heads => _heads;
        public bool IsUniform => _uniform;
        public IFeedForward? Query => _query;
        public IFeedForward? Key => _key;
        public IFeedForward Value => _value;
        // explicit: NodeBase.Output is the node's list of wires
        IFeedForward IMultiHeadSelfAttention.Output => _output;

        public IEnumerable<NodeBase> Parts
        {
            get
            {
                if (_query != null)
                    yield return _query;
                if (_key != null)
                    yield return _key;
                yield return _value;
                yield return _output;
            }
        }

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _query?.Dispose();
                _key?.Dispose();
                _value?.Dispose();
                _output?.Dispose();
            }
        }

        /// <summary>
        /// The forward pass: the attention's output and (when <paramref name="keep"/>) what the backward pass needs.
        /// <paramref name="input"/> must then stay as it is until the backward pass is over.
        /// </summary>
        internal (IMatrix<float> Output, Pass? Pass) Attend(IMatrix<float> input, LinearAlgebraProvider<float> lap, bool keep)
        {
            if (input.ColumnCount != _size)
                throw new ArgumentException($"Self-attention of {_size} values was given rows of {input.ColumnCount}");
            var rows = input.RowCount;
            var headSize = _size / _heads;
            var joined = lap.CreateMatrix(rows, _size, false);
            using var v = _value.Forward(input);

            IMatrix<float>[] queries = [], keys = [], values = [], weights = [];
            if (_uniform) {
                // every row gets the mean of the rows' values
                using var sums = v.ColumnSums();
                sums.MultiplyInPlace(1f / rows);
                joined.Segment.Clear();
                joined.AddToEachRow(sums.Segment);
            }
            else {
                using var q = _query!.Forward(input);
                using var k = _key!.Forward(input);
                var scale = 1f / MathF.Sqrt(headSize);
                if (keep) {
                    queries = new IMatrix<float>[_heads];
                    keys = new IMatrix<float>[_heads];
                    values = new IMatrix<float>[_heads];
                    weights = new IMatrix<float>[_heads];
                }
                for (uint h = 0; h < _heads; h++) {
                    var qh = TransformerMath.Columns(lap, q, h * headSize, headSize);
                    var kh = TransformerMath.Columns(lap, k, h * headSize, headSize);
                    var vh = TransformerMath.Columns(lap, v, h * headSize, headSize);

                    // K Q': column i holds row i's products with every row's key - a row's softmax is then over one run of memory
                    var wh = kh.TransposeAndMultiply(qh);
                    TransformerMath.SoftmaxColumns(wh, scale);
                    using (var result = wh.TransposeThisAndMultiply(vh))
                        TransformerMath.SetColumns(joined, h * headSize, result);

                    if (keep) {
                        queries[h] = qh;
                        keys[h] = kh;
                        values[h] = vh;
                        weights[h] = wh;
                    }
                    else {
                        qh.Dispose();
                        kh.Dispose();
                        vh.Dispose();
                        wh.Dispose();
                    }
                }
            }

            var output = _output.Forward(joined);
            if (keep)
                return (output, new Pass(input, joined, queries, keys, values, weights));
            joined.Dispose();
            return (output, null);
        }

        /// <summary>
        /// The backward pass: hands the errors of the projections' weights and biases to the learning context and returns the error
        /// of the input, a new matrix. <paramref name="error"/> is read only.
        /// </summary>
        internal IMatrix<float> Backward(Pass pass, IMatrix<float> error, ILearningContext learningContext, LinearAlgebraProvider<float> lap)
        {
            var rows = error.RowCount;
            var headSize = _size / _heads;

            // through the output projection (the learning context takes a matrix of its own as the bias's error)
            using var joinedError = TransformerMath.Backward(_output, pass.Joined, error.Clone(), learningContext);
            var valueError = lap.CreateMatrix(rows, _size, false);

            if (_uniform) {
                // each row's value went into every row's result with weight 1 / rows
                using var sums = joinedError.ColumnSums();
                sums.MultiplyInPlace(1f / rows);
                valueError.Segment.Clear();
                valueError.AddToEachRow(sums.Segment);
                return TransformerMath.Backward(_value, pass.Input, valueError, learningContext);
            }

            var queryError = lap.CreateMatrix(rows, _size, false);
            var keyError = lap.CreateMatrix(rows, _size, false);
            var scale = 1f / MathF.Sqrt(headSize);
            for (uint h = 0; h < _heads; h++) {
                using var resultError = TransformerMath.Columns(lap, joinedError, h * headSize, headSize);
                var wh = pass.Weights[h];

                // the values: weights' x the result's error
                using (var vhError = wh.Multiply(resultError))
                    TransformerMath.SetColumns(valueError, h * headSize, vhError);

                // the weights (transposed, as they are kept): V x the result's error'; then back through each row's softmax
                using var scoreError = pass.Values[h].TransposeAndMultiply(resultError);
                TransformerMath.SoftmaxColumnsBackward(wh, scoreError, scale);

                // the scores were K Q': the queries' error is its transpose x K, the keys' is it x Q
                using (var qhError = scoreError.TransposeThisAndMultiply(pass.Keys[h]))
                    TransformerMath.SetColumns(queryError, h * headSize, qhError);
                using (var khError = scoreError.Multiply(pass.Queries[h]))
                    TransformerMath.SetColumns(keyError, h * headSize, khError);
            }

            // through the three projections of the input
            var ret = TransformerMath.Backward(_value, pass.Input, valueError, learningContext);
            using (var fromQuery = TransformerMath.Backward(_query!, pass.Input, queryError, learningContext))
                ret.AddInPlace(fromQuery);
            using (var fromKey = TransformerMath.Backward(_key!, pass.Input, keyError, learningContext))
                ret.AddInPlace(fromKey);
            return ret;
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var (output, pass) = Attend(signal.GetMatrix(), context.GetLinearAlgebraProvider(), context.LearningContext != null);
            return (this, signal.ReplaceWith(output), pass == null ? null : () => new Backpropagation(this, pass));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("MHSA", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_size);
            writer.Write((int)_heads);
            writer.Write(_uniform);
            _value.WriteTo(writer);
            _output.WriteTo(writer);
            if (!_uniform) {
                _query!.WriteTo(writer);
                _key!.WriteTo(writer);
            }
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            // read into an existing node (LoadParameters): the checkpoint is read into a node of its own first, and this node changes
            // only once all of it fits - a checkpoint of other shapes is refused and leaves the node as it was
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_value != null) {
                using var saved = GenericActivator.CreateUninitialized<MultiHeadSelfAttention>();
                saved.ReadFrom(factory, reader);
                CheckFits(saved);
                TakeFrom(saved);
                return;
            }

            _size = (uint)reader.ReadInt32();
            _heads = (uint)reader.ReadInt32();
            _uniform = reader.ReadBoolean();

            // a node made from a saved graph has no layers yet: each is made empty (no constructor runs, so it is given its id and
            // name, which follow from this node's) and reads its own weights, bias and optimisers
            _value = ReadPart("value", factory, reader);
            _output = ReadPart("output", factory, reader);
            if (!_uniform) {
                _query = ReadPart("query", factory, reader);
                _key = ReadPart("key", factory, reader);
            }
        }

        FeedForward ReadPart(string what, GraphFactory factory, BinaryReader reader)
        {
            var ret = TransformerMath.Part(GenericActivator.CreateUninitialized<FeedForward>(), this, what);
            ret.ReadFrom(factory, reader);
            return ret;
        }

        /// <summary>
        /// Throws unless <paramref name="saved"/> (a node read from a checkpoint) has this node's size and its layers have the shapes
        /// of this node's; changes nothing. Its number of heads and its kind (uniform or not) may differ
        /// </summary>
        internal void CheckFits(MultiHeadSelfAttention saved)
        {
            if (saved._size != _size)
                throw new ArgumentException($"The checkpoint's self-attention is over rows of {saved._size}, this node's over rows of {_size}: nothing was loaded");
            TransformerMath.CheckFits(_value, saved._value, "value projection");
            TransformerMath.CheckFits(_output, saved._output, "output projection");
            if (_query != null && saved._query != null)
                TransformerMath.CheckFits(_query, saved._query, "query projection");
            if (_key != null && saved._key != null)
                TransformerMath.CheckFits(_key, saved._key, "key projection");
        }

        /// <summary>
        /// This node becomes what <paramref name="saved"/> is (after <see cref="CheckFits"/>): its layers keep their matrices and
        /// optimisers and take the saved values; queries and keys it has no longer are disposed, and saved ones it did not have move
        /// here (they are then no longer saved's)
        /// </summary>
        internal void TakeFrom(MultiHeadSelfAttention saved)
        {
            _heads = saved._heads;
            TransformerMath.TakeValues(_value, saved._value);
            TransformerMath.TakeValues(_output, saved._output);
            if (saved._uniform) {
                _query?.Dispose();
                _key?.Dispose();
                _query = _key = null;
            }
            else if (_query == null || _key == null) {
                _query?.Dispose();
                _key?.Dispose();
                _query = TransformerMath.Part(saved._query!, this, "query");
                _key = TransformerMath.Part(saved._key!, this, "key");
                saved._query = saved._key = null;
            }
            else {
                TransformerMath.TakeValues(_query, saved._query!);
                TransformerMath.TakeValues(_key, saved._key!);
            }
            _uniform = saved._uniform;
        }
    }
}
