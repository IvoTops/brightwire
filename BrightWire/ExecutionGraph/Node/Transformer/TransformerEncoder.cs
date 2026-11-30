using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using BrightData;
using BrightData.Helper;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Layer;

namespace BrightWire.ExecutionGraph.Node.Transformer
{
    /// <summary>
    /// A transformer encoder block over the ROWS of the signal (the rows of a mini batch are the tokens)
    /// https://arxiv.org/abs/1706.03762, with the normalisation before each half (https://arxiv.org/abs/2002.04745)
    ///
    ///   y = x + drop out(attention(normalise(x)))
    ///   z = y + drop out(output(relu(hidden(normalise(y)))))
    ///
    /// Size in = size out, so blocks can follow each other. The two skip connections are worked out inside the node: the error of
    /// the input is the SUM of the errors along both paths (wired as branches of a graph they would be averaged where the paths
    /// meet). Its parts are a <see cref="LayerNormalisation"/> and a <see cref="MultiHeadSelfAttention"/> for the first half, a
    /// LayerNormalisation and two feed forward layers for the second; each part trains its own weights through the optimiser.
    /// With ZERO OUTPUT the two halves' last layers start as zeros: the block starts by passing its input on unchanged, and learns
    /// what to add.
    /// Drop out only while training (the kept values scaled by 1 / (share kept)), drawn from the context's random numbers.
    /// </summary>
    internal class TransformerEncoder : NodeBase, ITransformerEncoder, INodeWithParts
    {
        uint _size, _hiddenSize;
        float _dropOut;
        BrightDataContext _context;
        LayerNormalisation _attentionNormalisation, _feedForwardNormalisation;
        MultiHeadSelfAttention _attention;
        FeedForward _hidden, _output;

        /// <summary>
        /// What a forward pass keeps for its backward pass
        /// </summary>
        sealed class Pass : IDisposable
        {
            public required LayerNormalisation.Pass AttentionNormalisation { get; init; }
            public required IMatrix<float> AttentionInput { get; init; }
            public required MultiHeadSelfAttention.Pass Attention { get; init; }
            public IMatrix<float>? AttentionFilter { get; init; }
            public required LayerNormalisation.Pass FeedForwardNormalisation { get; init; }
            public required IMatrix<float> HiddenInput { get; init; }
            public required IMatrix<float> Hidden { get; init; }
            public IMatrix<float>? FeedForwardFilter { get; init; }

            public void Dispose()
            {
                AttentionNormalisation.Dispose();
                AttentionInput.Dispose();
                Attention.Dispose();
                AttentionFilter?.Dispose();
                FeedForwardNormalisation.Dispose();
                HiddenInput.Dispose();
                Hidden.Dispose();
                FeedForwardFilter?.Dispose();
            }
        }

        class Backpropagation(TransformerEncoder source, Pass pass) : SingleBackpropagationBase<TransformerEncoder>(source)
        {
            protected override void DisposeMemory(bool isDisposing)
            {
                if (isDisposing)
                    pass.Dispose();
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var lap = context.GetLinearAlgebraProvider();
                var learningContext = context.LearningContext!;
                var error = errorSignal.GetMatrix();

                // the feed forward half: output layer, the ReLU, hidden layer, normalisation. Each layer's error matrix goes to the
                // learning context as that layer's bias error
                var outputError = pass.FeedForwardFilter != null ? error.PointwiseMultiply(pass.FeedForwardFilter) : error.Clone();
                var hiddenError = TransformerMath.Backward(_source._output, pass.Hidden, outputError, learningContext);
                ReluBackward(hiddenError, pass.Hidden);
                IMatrix<float> middleError;
                using (var normalisedError = TransformerMath.Backward(_source._hidden, pass.HiddenInput, hiddenError, learningContext))
                    middleError = _source._feedForwardNormalisation.Backward(pass.FeedForwardNormalisation, normalisedError, learningContext, lap);

                // the skip connection around it: the error of y is the block's error plus what came through the half
                middleError.AddInPlace(error);

                // the attention half, and the skip connection around it
                IMatrix<float> ret;
                var attentionError = pass.AttentionFilter != null ? middleError.PointwiseMultiply(pass.AttentionFilter) : middleError;
                try {
                    using var normalisedError = _source._attention.Backward(pass.Attention, attentionError, learningContext, lap);
                    ret = _source._attentionNormalisation.Backward(pass.AttentionNormalisation, normalisedError, learningContext, lap);
                }
                finally {
                    if (!ReferenceEquals(attentionError, middleError))
                        attentionError.Dispose();
                }
                ret.AddInPlace(middleError);
                middleError.Dispose();
                return errorSignal.ReplaceWith(ret);
            }
        }

#pragma warning disable 8618
        public TransformerEncoder(GraphFactory factory, uint size, uint heads, uint hiddenSize, float dropOut, bool uniformAttention, bool zeroOutput, string? name = null) : base(name)
#pragma warning restore 8618
        {
            if (dropOut is < 0f or >= 1f)
                throw new ArgumentException($"The drop out share ({dropOut}) must be at least 0 and below 1");
            _size = size;
            _hiddenSize = hiddenSize;
            _dropOut = dropOut;
            _context = factory.Context;

            // each part's id and name follow from this node's (TransformerMath.Part); the attention's are also given to its
            // constructor, as its own parts' follow from them
            _attentionNormalisation = TransformerMath.Part(new LayerNormalisation(factory, size, 1e-5f), this, "normalisation1");
            _attention = TransformerMath.Part(new MultiHeadSelfAttention(factory, size, heads, uniformAttention, zeroOutput, name != null ? name + "_attention" : null, Id + "_attention"), this, "attention");
            _feedForwardNormalisation = TransformerMath.Part(new LayerNormalisation(factory, size, 1e-5f), this, "normalisation2");
            _hidden = TransformerMath.Part((FeedForward)factory.CreateFeedForward(size, hiddenSize), this, "hidden");
            _output = TransformerMath.Part((FeedForward)factory.CreateFeedForward(hiddenSize, size), this, "output");
            if (zeroOutput) {
                _output.Weight.Segment.Clear();
                _output.Bias.Segment.Clear();
            }
        }

        public uint Size => _size;
        public float DropOut => _dropOut;
        public ILayerNormalisation AttentionNormalisation => _attentionNormalisation;
        public IMultiHeadSelfAttention Attention => _attention;
        public ILayerNormalisation FeedForwardNormalisation => _feedForwardNormalisation;
        public IFeedForward Hidden => _hidden;
        // explicit: NodeBase.Output is the node's list of wires
        IFeedForward ITransformerEncoder.Output => _output;

        public IEnumerable<NodeBase> Parts => [_attentionNormalisation, _attention, _feedForwardNormalisation, _hidden, _output];

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _attentionNormalisation?.Dispose();
                _attention?.Dispose();
                _feedForwardNormalisation?.Dispose();
                _hidden?.Dispose();
                _output?.Dispose();
            }
        }

        static void Relu(IMatrix<float> matrix)
        {
            var values = TransformerMath.Edit(matrix.Segment, out var copy);
            for (var i = 0; i < values.Length; i++) {
                if (values[i] < 0f)
                    values[i] = 0f;
            }
            TransformerMath.Store(matrix.Segment, copy);
        }

        // the error stays where the ReLU let the value through
        static void ReluBackward(IMatrix<float> error, IMatrix<float> output)
        {
            var o = TransformerMath.Read(output.Segment);
            var e = TransformerMath.Edit(error.Segment, out var copy);
            for (var i = 0; i < e.Length; i++) {
                if (o[i] <= 0f)
                    e[i] = 0f;
            }
            TransformerMath.Store(error.Segment, copy);
        }

        // for each value 0 (dropped) or 1 / (share kept)
        IMatrix<float> DropOutFilter(LinearAlgebraProvider<float> lap, uint rows, uint columns)
        {
            var ret = lap.CreateMatrix(rows, columns, false);
            var values = TransformerMath.Edit(ret.Segment, out var copy);
            var kept = 1f / (1f - _dropOut);
            var random = _context.Random;
            for (var i = 0; i < values.Length; i++)
                values[i] = random.NextSingle() < _dropOut ? 0f : kept;
            TransformerMath.Store(ret.Segment, copy);
            return ret;
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var lap = context.GetLinearAlgebraProvider();
            var training = context.LearningContext != null;
            var dropping = training && _dropOut > 0f;
            var x = signal.GetMatrix();

            // y = x + drop out(attention(normalise(x)))
            var (attentionInput, attentionNormalisationPass) = _attentionNormalisation.Normalise(x, lap, training);
            var (y, attentionPass) = _attention.Attend(attentionInput, lap, training);
            var attentionFilter = dropping ? DropOutFilter(lap, y.RowCount, y.ColumnCount) : null;
            if (attentionFilter != null)
                y.PointwiseMultiplyInPlace(attentionFilter);
            y.AddInPlace(x);

            // z = y + drop out(output(relu(hidden(normalise(y)))))
            var (hiddenInput, feedForwardNormalisationPass) = _feedForwardNormalisation.Normalise(y, lap, training);
            var hidden = _hidden.Forward(hiddenInput);
            Relu(hidden);
            var z = _output.Forward(hidden);
            var feedForwardFilter = dropping ? DropOutFilter(lap, z.RowCount, z.ColumnCount) : null;
            if (feedForwardFilter != null)
                z.PointwiseMultiplyInPlace(feedForwardFilter);
            z.AddInPlace(y);
            y.Dispose();

            if (!training) {
                attentionInput.Dispose();
                hiddenInput.Dispose();
                hidden.Dispose();
                return (this, signal.ReplaceWith(z), null);
            }

            var pass = new Pass {
                AttentionNormalisation = attentionNormalisationPass!,
                AttentionInput = attentionInput,
                Attention = attentionPass!,
                AttentionFilter = attentionFilter,
                FeedForwardNormalisation = feedForwardNormalisationPass!,
                HiddenInput = hiddenInput,
                Hidden = hidden,
                FeedForwardFilter = feedForwardFilter
            };
            return (this, signal.ReplaceWith(z), () => new Backpropagation(this, pass));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("TE", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_size);
            writer.Write((int)_hiddenSize);
            writer.Write(_dropOut);
            _attentionNormalisation.WriteTo(writer);
            _attention.WriteTo(writer);
            _feedForwardNormalisation.WriteTo(writer);
            _hidden.WriteTo(writer);
            _output.WriteTo(writer);
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            // read into an existing node (LoadParameters): the checkpoint is read into a node of its own first, and this node changes
            // only once all of it fits - a checkpoint of other shapes is refused and leaves the node as it was
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_attention != null) {
                using var saved = GenericActivator.CreateUninitialized<TransformerEncoder>();
                saved.ReadFrom(factory, reader);
                if (saved._size != _size || saved._hiddenSize != _hiddenSize)
                    throw new ArgumentException($"The checkpoint's encoder block is of {saved._size} values with {saved._hiddenSize} hidden, this node's of {_size} with {_hiddenSize}: nothing was loaded");
                _attentionNormalisation.CheckFits(saved._attentionNormalisation);
                _attention.CheckFits(saved._attention);
                _feedForwardNormalisation.CheckFits(saved._feedForwardNormalisation);
                TransformerMath.CheckFits(_hidden, saved._hidden, "hidden layer");
                TransformerMath.CheckFits(_output, saved._output, "output layer");

                // all of it fits: this node becomes what was saved
                _context = factory.Context;
                _dropOut = saved._dropOut;
                _attentionNormalisation.TakeFrom(saved._attentionNormalisation);
                _attention.TakeFrom(saved._attention);
                _feedForwardNormalisation.TakeFrom(saved._feedForwardNormalisation);
                TransformerMath.TakeValues(_hidden, saved._hidden);
                TransformerMath.TakeValues(_output, saved._output);
                return;
            }

            _context = factory.Context;
            _size = (uint)reader.ReadInt32();
            _hiddenSize = (uint)reader.ReadInt32();
            _dropOut = reader.ReadSingle();

            // a node made from a saved graph has no parts yet: each is made empty (no constructor runs, so it is given its id and
            // name, which follow from this node's - the attention's before it reads, as its own parts' follow from them) and reads
            // its own state
            _attentionNormalisation = ReadPart<LayerNormalisation>("normalisation1", factory, reader);
            _attention = ReadPart<MultiHeadSelfAttention>("attention", factory, reader);
            _feedForwardNormalisation = ReadPart<LayerNormalisation>("normalisation2", factory, reader);
            _hidden = ReadPart<FeedForward>("hidden", factory, reader);
            _output = ReadPart<FeedForward>("output", factory, reader);
        }

        T ReadPart<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors | DynamicallyAccessedMemberTypes.NonPublicConstructors)] T>(string what, GraphFactory factory, BinaryReader reader) where T : NodeBase
        {
            var ret = TransformerMath.Part(GenericActivator.CreateUninitialized<T>(), this, what);
            ret.ReadFrom(factory, reader);
            return ret;
        }
    }
}
