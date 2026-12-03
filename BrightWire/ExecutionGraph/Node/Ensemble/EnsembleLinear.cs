using System;
using System.Collections.Generic;
using System.IO;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.ExecutionGraph.Node.Ensemble
{
    /// <summary>
    /// A linear layer for each member of an ensemble, nothing shared: TabM's prediction heads (https://arxiv.org/abs/2410.24210)
    ///
    /// Member m's result of its rows x is x W_m + b_m. The signal holds the members' rows one member after the other: members x n
    /// rows in, members x n rows out. Every weight and bias starts as a draw between -1 / sqrt(input size) and +1 / sqrt(input size).
    /// The errors handed to the learning context are sums over the rows.
    /// </summary>
    internal class EnsembleLinear : NodeBase, IEnsembleLinear, INodeWithParts
    {
        uint _members, _inputSize, _outputSize;
        // the members' weights side by side (input size x members * output size) and their biases (members x output size)
        TrainedMatrix _weight, _bias;

        class Backpropagation(EnsembleLinear source, IMatrix<float> input) : SingleBackpropagationBase<EnsembleLinear>(source)
        {
            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var ret = _source.Backward(input, errorSignal.GetMatrix(), context.LearningContext, context.GetLinearAlgebraProvider());
                return errorSignal.ReplaceWith(ret);
            }
        }

#pragma warning disable 8618
        public EnsembleLinear(GraphFactory factory, uint members, uint inputSize, uint outputSize, string? name = null) : base(name)
#pragma warning restore 8618
        {
            if (members == 0 || inputSize == 0 || outputSize == 0)
                throw new ArgumentException($"Linear layers of {members} members, {inputSize} in and {outputSize} out");
            _members = members;
            _inputSize = inputSize;
            _outputSize = outputSize;
            var lap = factory.LinearAlgebraProvider;
            var limit = 1f / MathF.Sqrt(inputSize);
            SetParts(factory, EnsembleMath.Uniform(lap, inputSize, members * outputSize, limit), EnsembleMath.Uniform(lap, members, outputSize, limit));
        }

        void SetParts(GraphFactory factory, IMatrix<float> weight, IMatrix<float> bias)
        {
            _weight = TransformerMath.Part(new TrainedMatrix(factory, weight, true), this, "weight");
            _bias = TransformerMath.Part(new TrainedMatrix(factory, bias, false), this, "bias");
        }

        public uint Members => _members;
        public uint InputSize => _inputSize;
        public uint OutputSize => _outputSize;
        public IMatrix<float> Weight => _weight.Values;
        public IMatrix<float> Bias => _bias.Values;

        public IEnumerable<NodeBase> Parts => [_weight, _bias];

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _weight?.Dispose();
                _bias?.Dispose();
            }
        }

        /// <summary>
        /// The forward pass: each member's rows through the member's own layer
        /// </summary>
        internal IMatrix<float> Forward(IMatrix<float> input, LinearAlgebraProvider<float> lap)
        {
            if (input.ColumnCount != _inputSize)
                throw new ArgumentException($"Linear layers of {_inputSize} inputs were given rows of {input.ColumnCount}");
            var k = (int)_members;
            var inputs = (int)_inputSize;
            var outputs = (int)_outputSize;
            var n = EnsembleMath.RowsAMember(input, _members, "The linear layers' input");
            var rows = n * k;

            var output = lap.CreateMatrix((uint)rows, _outputSize, false);
            var x = TransformerMath.Read(input.Segment);
            var weight = TransformerMath.Read(_weight.Values.Segment);
            var bias = TransformerMath.Read(_bias.Values.Segment);
            var y = EnsembleMath.Fresh(output.Segment, out var yCopy);
            for (var m = 0; m < k; m++) {
                for (var c = 0; c < outputs; c++) {
                    // a member's rows of a column are one run of memory
                    var into = y.Slice(c * rows + m * n, n);
                    into.Fill(bias[c * k + m]);
                    var w = weight.Slice((m * outputs + c) * inputs, inputs);
                    for (var j = 0; j < inputs; j++)
                        EnsembleMath.AddScaled(x.Slice(j * rows + m * n, n), w[j], into);
                }
            }
            TransformerMath.Store(output.Segment, yCopy);
            return output;
        }

        /// <summary>
        /// The backward pass: hands the errors of the weights and the biases to the learning context (when there is one) and
        /// returns the error of the input, a new matrix. <paramref name="error"/> is read only.
        /// </summary>
        internal IMatrix<float> Backward(IMatrix<float> input, IMatrix<float> error, ILearningContext? learningContext, LinearAlgebraProvider<float> lap)
        {
            var k = (int)_members;
            var inputs = (int)_inputSize;
            var outputs = (int)_outputSize;
            if (error.ColumnCount != _outputSize || error.RowCount != input.RowCount)
                throw new ArgumentException($"Linear layers that made {input.RowCount} x {_outputSize} were handed an error of {error.RowCount} x {error.ColumnCount}");
            var rows = (int)error.RowCount;
            var n = rows / k;

            var ret = lap.CreateMatrix(input.RowCount, _inputSize, true);
            var weightError = lap.CreateMatrix(_inputSize, _members * _outputSize, false);
            var biasError = lap.CreateMatrix(_members, _outputSize, false);
            var x = TransformerMath.Read(input.Segment);
            var e = TransformerMath.Read(error.Segment);
            var weight = TransformerMath.Read(_weight.Values.Segment);
            var dx = EnsembleMath.Fresh(ret.Segment, out var dxCopy);
            var dWeight = EnsembleMath.Fresh(weightError.Segment, out var dWeightCopy);
            var dBias = EnsembleMath.Fresh(biasError.Segment, out var dBiasCopy);
            for (var m = 0; m < k; m++) {
                for (var c = 0; c < outputs; c++) {
                    var from = e.Slice(c * rows + m * n, n);
                    dBias[c * k + m] = EnsembleMath.Sum(from);
                    var w = weight.Slice((m * outputs + c) * inputs, inputs);
                    var dw = dWeight.Slice((m * outputs + c) * inputs, inputs);
                    for (var j = 0; j < inputs; j++) {
                        dw[j] = EnsembleMath.Dot(x.Slice(j * rows + m * n, n), from);
                        EnsembleMath.AddScaled(from, w[j], dx.Slice(j * rows + m * n, n));
                    }
                }
            }
            TransformerMath.Store(ret.Segment, dxCopy);
            TransformerMath.Store(weightError.Segment, dWeightCopy);
            TransformerMath.Store(biasError.Segment, dBiasCopy);

            if (learningContext != null) {
                learningContext.AddError(NodeErrorType.Weight, _weight, weightError);
                learningContext.AddError(NodeErrorType.Weight, _bias, biasError);
            }
            else {
                weightError.Dispose();
                biasError.Dispose();
            }
            return ret;
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var input = signal.GetMatrix();
            var output = Forward(input, context.GetLinearAlgebraProvider());
            return (this, signal.ReplaceWith(output), context.LearningContext == null ? null : () => new Backpropagation(this, input));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("EL", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_members);
            writer.Write((int)_inputSize);
            writer.Write((int)_outputSize);
            _weight.Values.WriteTo(writer);
            _bias.Values.WriteTo(writer);
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            // everything is read (and checked against the sizes that came with it) before anything changes
            var lap = factory.LinearAlgebraProvider;
            var members = (uint)reader.ReadInt32();
            var inputSize = (uint)reader.ReadInt32();
            var outputSize = (uint)reader.ReadInt32();
            var weight = EnsembleMath.Read(factory, reader, inputSize, members * outputSize, "ensemble's linear weights");
            var bias = EnsembleMath.Read(factory, reader, members, outputSize, "ensemble's linear biases");

            // a node made from a saved graph has no matrices yet
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_weight == null) {
                _members = members;
                _inputSize = inputSize;
                _outputSize = outputSize;
                SetParts(factory, weight.Create(lap), bias.Create(lap));
                return;
            }

            // read into existing layers (LoadParameters): a checkpoint of other sizes is refused and the layers stay as they were
            if (members != _members || inputSize != _inputSize || outputSize != _outputSize)
                throw new ArgumentException($"The checkpoint's linear layers are {members} members, {inputSize} -> {outputSize}; these {_members} members, {_inputSize} -> {_outputSize}: nothing was loaded");
            weight.CopyTo(_weight.Values);
            bias.CopyTo(_bias.Values);
        }
    }

    /// <summary>
    /// The mean of an ensemble's members (TabM's prediction). While training the members' rows pass unchanged: each member meets
    /// the loss on its own, which is how TabM is trained (the error metric gets members x n rows for n targets:
    /// GraphFactory.ErrorMetricProvider.PerMember). When the graph is executed the members' rows (one member after the other)
    /// become their mean: members x n rows in, n rows out.
    /// </summary>
    internal class EnsembleMean : NodeBase, IEnsembleMean
    {
        uint _members;

        public EnsembleMean(uint members, string? name = null) : base(name)
        {
            if (members == 0)
                throw new ArgumentException("The mean of no members");
            _members = members;
        }

        public uint Members => _members;

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            // training: the members' rows as they are; with no backward step of this node's own the error passes unchanged too
            if (context.LearningContext != null)
                return (this, signal, null);

            var input = signal.GetMatrix();
            var n = EnsembleMath.RowsAMember(input, _members, "The members' rows");
            var rows = (int)input.RowCount;
            var columns = (int)input.ColumnCount;
            var output = context.GetLinearAlgebraProvider().CreateMatrix((uint)n, input.ColumnCount, true);
            var x = TransformerMath.Read(input.Segment);
            var y = EnsembleMath.Fresh(output.Segment, out var copy);
            for (var c = 0; c < columns; c++) {
                var into = y.Slice(c * n, n);
                for (var m = 0; m < _members; m++)
                    EnsembleMath.Add(x.Slice(c * rows + m * n, n), into);
                EnsembleMath.Multiply(into, 1f / _members, into);
            }
            TransformerMath.Store(output.Segment, copy);
            return (this, signal.ReplaceWith(output), null);
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("EM", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_members);
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            var members = (uint)reader.ReadInt32();
            if (members == 0)
                throw new InvalidDataException("A saved mean of no members");

            // read into an existing node (LoadParameters; a node made from a saved graph has no member count yet): a checkpoint of
            // another member count is refused and the node stays as it was - the layers before it still hand it its own members'
            // rows, which another count would cut into the wrong groups
            if (_members != 0 && members != _members)
                throw new ArgumentException($"The checkpoint's mean is of {members} members, this node's of {_members}: nothing was loaded");
            _members = members;
        }
    }
}
