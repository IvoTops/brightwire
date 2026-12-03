using System;
using System.Collections.Generic;
using System.IO;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.ExecutionGraph.Node.Ensemble
{
    /// <summary>
    /// A feed forward layer of an ensemble whose members share the weight matrix
    /// BatchEnsemble: https://arxiv.org/abs/2002.06715, as TabM uses it: https://arxiv.org/abs/2410.24210
    ///
    /// Member m's result of its rows x:
    ///   ((x * r_m) W) * s_m + b_m
    /// W (input size x output size) is shared; each member has a scale for each input (r_m), a scale for each output (s_m) and a
    /// bias (b_m) of its own. The signal holds the members' rows one member after the other (rows 0..n-1 member 0's, n..2n-1
    /// member 1's ...): members x n rows in, members x n rows out. With a SHARED INPUT (the ensemble's first layer) every member
    /// reads the same n rows, and members x n rows come out.
    ///
    /// How it starts (TabM): W and the bias as draws between -1 / sqrt(input size) and +1 / sqrt(input size), the bias the same
    /// for every member; the output scales 1; the input scales as asked for (<see cref="EnsembleScaling"/>) - random in an
    /// ensemble's first layer, which is what makes the members differ, and 1 in the layers after it.
    ///
    /// Each pass is ONE product of the provider's, whatever the number of members (a product a member leaves the provider's
    /// threads nothing to share: measured, 32 members of 800 rows x 1,285 inputs kept 1.4 cores busy):
    ///  - a shared input times the MEMBERS' WEIGHTS SIDE BY SIDE - W with each row times a member's scale of that input, member
    ///    after member (input size x members * output size) - so the input itself is never copied or scaled;
    ///  - the SCALED ROWS: the members' rows, each times its member's input scales, times W.
    /// A shared input of FEW ROWS goes the second way too, its rows scaled once for each member: the members' weights are
    /// members x inputs x outputs values to make whatever the rows (80 MB for 32 members of 1,285 inputs and 512 outputs - for a
    /// single row to predict as for a batch), the scaled rows members x rows x inputs. Where the two cross was measured
    /// (2026-12-01: the AVX-512 provider, 32 members, 1,285 inputs, 128 / 256 / 512 outputs, 1 to 1,024 rows, on a machine busy
    /// with other work; a row: 0.3 - 0.5 ms scaled against 3 - 24 ms): a training pass that is not asked for its input's error
    /// is faster on the members' weights from about as many rows as the layer has outputs; a pass that is asked for it (the
    /// scaled rows' way has it nearly for nothing) and a pass outside training from about twice that.
    /// The errors handed to the learning context are sums over the rows, the bias's too (a plain feed forward layer hands its
    /// bias the rows' mean).
    /// </summary>
    internal class BatchEnsembleFeedForward : NodeBase, IBatchEnsembleFeedForward, INodeWithParts
    {
        uint _members, _inputSize, _outputSize;
        bool _sharedInput;
        TrainedMatrix _weight, _inputScale, _outputScale, _bias;

        /// <summary>How a shared input's product is made</summary>
        internal enum SharedInputWay
        {
            /// <summary>By the rows (the class's summary): the members' weights side by side from enough rows on, the scaled rows below that</summary>
            ByRows,
            MembersWeights,
            ScaledRows
        }

        /// <summary>For tests and measurements: every layer's way with a shared input</summary>
        internal static SharedInputWay SharedInput = SharedInputWay.ByRows;

        // leanTraining: a training pass whose input's error will not be asked for
        bool UsesMembersWeights(int rowsAMember, bool leanTraining) => _sharedInput && SharedInput switch {
            SharedInputWay.MembersWeights => true,
            SharedInputWay.ScaledRows => false,
            _ => rowsAMember >= (leanTraining ? _outputSize : 2L * _outputSize)
        };

        /// <summary>
        /// What a forward pass keeps for its backward pass: what the node was given (not the pass's own); the members' rows times
        /// their input scales (null when the product was made on the members' weights side by side); and the products before the
        /// output scales and the bias - rows x output size, or on the members' weights n x members * output size (member m's
        /// output c in column m * output size + c)
        /// </summary>
        internal sealed class Pass(IMatrix<float> input, IMatrix<float>? scaled, IMatrix<float> products) : IDisposable
        {
            public IMatrix<float> Input { get; } = input;
            public IMatrix<float>? Scaled { get; } = scaled;
            public IMatrix<float> Products { get; } = products;

            public void Dispose()
            {
                Scaled?.Dispose();
                Products.Dispose();
            }
        }

        class Backpropagation(BatchEnsembleFeedForward source, Pass pass) : SingleBackpropagationBase<BatchEnsembleFeedForward>(source)
        {
            protected override void DisposeMemory(bool isDisposing)
            {
                if (isDisposing)
                    pass.Dispose();
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                // the error of the input is not worked out when nothing before this layer can use it (a network's first layer, when
                // the caller set SkipInputError): for a shared input it is a product as large as the forward pass's
                var isErrorNeeded = context is not Engine.Helper.TrainingGraphSequenceContext training || training.IsInputErrorNeeded(_source);
                var ret = _source.Backward(pass, errorSignal.GetMatrix(), context.LearningContext, context.GetLinearAlgebraProvider(), isErrorNeeded);
                return ret is null ? ExecutionGraph.Helper.GraphData.Null : errorSignal.ReplaceWith(ret);
            }
        }

#pragma warning disable 8618
        public BatchEnsembleFeedForward(GraphFactory factory, uint members, uint inputSize, uint outputSize, bool sharedInput, EnsembleScaling inputScaling, uint[]? scalingChunks, string? name = null) : base(name)
#pragma warning restore 8618
        {
            if (members == 0 || inputSize == 0 || outputSize == 0)
                throw new ArgumentException($"An ensemble layer of {members} members, {inputSize} in and {outputSize} out");
            _members = members;
            _inputSize = inputSize;
            _outputSize = outputSize;
            _sharedInput = sharedInput;

            var lap = factory.LinearAlgebraProvider;
            var limit = 1f / MathF.Sqrt(inputSize);
            var weight = EnsembleMath.Uniform(lap, inputSize, outputSize, limit);
            var inputScale = EnsembleMath.Scales(lap, members, inputSize, inputScaling, scalingChunks);
            var outputScale = EnsembleMath.Scales(lap, members, outputSize, EnsembleScaling.Ones, null);

            // one bias for all the members to start from
            var bias = lap.CreateMatrix(members, outputSize, false);
            var values = new float[members * outputSize];
            for (var c = 0; c < outputSize; c++)
                values.AsSpan((int)(c * members), (int)members).Fill(EnsembleMath.Uniform(lap.Context.Random, limit));
            bias.Segment.CopyFrom(values);

            SetParts(factory, weight, inputScale, outputScale, bias);
        }

        void SetParts(GraphFactory factory, IMatrix<float> weight, IMatrix<float> inputScale, IMatrix<float> outputScale, IMatrix<float> bias)
        {
            // each part's id and name follow from this node's (TransformerMath.Part), so a saved and loaded node's parts get back
            // the ids they had; the scales and the bias get the kind of optimiser a layer's bias gets
            _weight = TransformerMath.Part(new TrainedMatrix(factory, weight, true), this, "weight");
            _inputScale = TransformerMath.Part(new TrainedMatrix(factory, inputScale, false), this, "inputscale");
            _outputScale = TransformerMath.Part(new TrainedMatrix(factory, outputScale, false), this, "outputscale");
            _bias = TransformerMath.Part(new TrainedMatrix(factory, bias, false), this, "bias");
        }

        public uint Members => _members;
        public uint InputSize => _inputSize;
        public uint OutputSize => _outputSize;
        public bool HasSharedInput => _sharedInput;
        public IMatrix<float> Weight => _weight.Values;
        public IMatrix<float> InputScale => _inputScale.Values;
        public IMatrix<float> OutputScale => _outputScale.Values;
        public IMatrix<float> Bias => _bias.Values;

        public IEnumerable<NodeBase> Parts => [_weight, _inputScale, _outputScale, _bias];

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _weight?.Dispose();
                _inputScale?.Dispose();
                _outputScale?.Dispose();
                _bias?.Dispose();
            }
        }

        // the members' weights side by side (input size x members * output size): member m's output c in column m * output size + c,
        // the shared weight's column c with each row times the member's scale of that input
        IMatrix<float> MembersWeights(LinearAlgebraProvider<float> lap)
        {
            var k = (int)_members;
            var inputs = (int)_inputSize;
            var outputs = (int)_outputSize;
            var ret = lap.CreateMatrix(_inputSize, _members * _outputSize, false);
            var weight = EnsembleMath.ReadMemory(_weight.Values.Segment);
            var inputScale = EnsembleMath.ReadMemory(_inputScale.Values.Segment);
            var values = EnsembleMath.FreshMemory(ret.Segment, out var copy);
            // members on the provider's threads: a member's weights are its own block of columns
            EnsembleMath.For(k, lap.MaxDegreeOfParallelism, (long)k * inputs * outputs, (first, last) => {
                var w = weight.Span;
                var s = inputScale.Span;
                var v = values.Span;
                var scale = new float[inputs];
                for (var m = first; m < last; m++) {
                    for (var j = 0; j < inputs; j++)
                        scale[j] = s[j * k + m];
                    for (var c = 0; c < outputs; c++)
                        EnsembleMath.Multiply(w.Slice(c * inputs, inputs), scale, v.Slice((m * outputs + c) * inputs, inputs));
                }
            });
            TransformerMath.Store(ret.Segment, copy);
            return ret;
        }

        /// <summary>
        /// The forward pass: the members' results, and (when <paramref name="keep"/>) what the backward pass needs.
        /// <paramref name="inputErrorExpected"/>: whether the backward pass will be asked for the input's error - which only
        /// decides the way a shared input's product is made (a backward pass gives what it is asked for either way)
        /// </summary>
        internal (IMatrix<float> Output, Pass? Pass) Forward(IMatrix<float> input, LinearAlgebraProvider<float> lap, bool keep, bool inputErrorExpected = true)
        {
            if (input.ColumnCount != _inputSize)
                throw new ArgumentException($"An ensemble layer of {_inputSize} inputs was given rows of {input.ColumnCount}");
            var k = (int)_members;
            var inputs = (int)_inputSize;
            var outputs = (int)_outputSize;
            var n = _sharedInput ? (int)input.RowCount : EnsembleMath.RowsAMember(input, _members, "An ensemble layer's input");
            var rows = n * k;

            var output = lap.CreateMatrix((uint)rows, _outputSize, false);
            var outputScale = EnsembleMath.ReadMemory(_outputScale.Values.Segment);
            var bias = EnsembleMath.ReadMemory(_bias.Values.Segment);
            var threads = lap.MaxDegreeOfParallelism;
            var sharedInput = _sharedInput;
            IMatrix<float>? scaled = null;
            IMatrix<float> products;
            var sideBySide = UsesMembersWeights(n, keep && !inputErrorExpected);
            if (sideBySide) {
                using var weights = MembersWeights(lap);
                products = input.Multiply(weights);
            }
            else {
                // a member's rows of a column are one run of memory (a shared input's: the column itself, for every member): times
                // the member's scale of that input - input columns on the provider's threads
                scaled = lap.CreateMatrix((uint)rows, _inputSize, false);
                var inputRows = (int)input.RowCount;
                var x = EnsembleMath.ReadMemory(input.Segment);
                var inputScale = EnsembleMath.ReadMemory(_inputScale.Values.Segment);
                var xs = EnsembleMath.FreshMemory(scaled.Segment, out var xsCopy);
                EnsembleMath.For(inputs, threads, (long)inputs * rows, (first, last) => {
                    var xv = x.Span;
                    var sv = inputScale.Span;
                    var xsv = xs.Span;
                    for (var j = first; j < last; j++) {
                        for (var m = 0; m < k; m++)
                            EnsembleMath.Multiply(xv.Slice(j * inputRows + (sharedInput ? 0 : m * n), n), sv[j * k + m], xsv.Slice(j * rows + m * n, n));
                    }
                });
                TransformerMath.Store(scaled.Segment, xsCopy);
                products = scaled.Multiply(_weight.Values);
            }

            // times the member's output scales, plus its bias - output columns on the provider's threads
            var p = EnsembleMath.ReadMemory(products.Segment);
            var y = EnsembleMath.FreshMemory(output.Segment, out var yCopy);
            EnsembleMath.For(outputs, threads, (long)outputs * rows, (first, last) => {
                var pv = p.Span;
                var os = outputScale.Span;
                var bv = bias.Span;
                var yv = y.Span;
                for (var c = first; c < last; c++) {
                    for (var m = 0; m < k; m++) {
                        var from = sideBySide ? pv.Slice((m * outputs + c) * n, n) : pv.Slice(c * rows + m * n, n);
                        EnsembleMath.MultiplyAdd(from, os[c * k + m], bv[c * k + m], yv.Slice(c * rows + m * n, n));
                    }
                }
            });
            TransformerMath.Store(output.Segment, yCopy);

            if (keep)
                return (output, new Pass(input, scaled, products));
            scaled?.Dispose();
            products.Dispose();
            return (output, null);
        }

        /// <summary>
        /// The backward pass: hands the errors of the weight, the scales and the bias to the learning context (when there is one)
        /// and returns the error of the input (a new matrix), or null when it is not asked for. <paramref name="error"/> is read only.
        /// </summary>
        internal IMatrix<float>? Backward(Pass pass, IMatrix<float> error, ILearningContext? learningContext, LinearAlgebraProvider<float> lap, bool inputErrorNeeded)
        {
            var k = (int)_members;
            var inputs = (int)_inputSize;
            var outputs = (int)_outputSize;
            var input = pass.Input;
            var rows = (int)error.RowCount;
            var n = rows / k;
            if (error.ColumnCount != _outputSize || rows != k * (_sharedInput ? (int)input.RowCount : (int)input.RowCount / k))
                throw new ArgumentException($"An ensemble layer of {k} members that was given {input.RowCount} rows was handed an error of {error.RowCount} x {error.ColumnCount}");

            var inputScaleError = lap.CreateMatrix(_members, _inputSize, false);
            var outputScaleError = lap.CreateMatrix(_members, _outputSize, false);
            var biasError = lap.CreateMatrix(_members, _outputSize, false);
            var e = EnsembleMath.ReadMemory(error.Segment);
            var z = EnsembleMath.ReadMemory(pass.Products.Segment);
            var weight = EnsembleMath.ReadMemory(_weight.Values.Segment);
            var inputScale = EnsembleMath.ReadMemory(_inputScale.Values.Segment);
            var outputScale = EnsembleMath.ReadMemory(_outputScale.Values.Segment);
            var dInputScale = EnsembleMath.FreshMemory(inputScaleError.Segment, out var dInputScaleCopy);
            var dOutputScale = EnsembleMath.FreshMemory(outputScaleError.Segment, out var dOutputScaleCopy);
            var dBias = EnsembleMath.FreshMemory(biasError.Segment, out var dBiasCopy);
            // how the forward pass made its products: on the members' weights side by side, or on the scaled rows
            var sideBySide = pass.Scaled == null;
            // the passes below run on the provider's threads, each value of a result made by one thread in the order the plain
            // loops made it: the same numbers on any number of threads
            var threads = lap.MaxDegreeOfParallelism;
            var sharedInput = _sharedInput;

            // the error of the products, laid out as the products are: a member's rows of the error times its output scales. On the
            // way: the rows' sums are the member's bias's error, their sums times the products its output scales' (output columns
            // on the threads)
            using var productError = lap.CreateMatrix(pass.Products.RowCount, pass.Products.ColumnCount, false);
            var pe = EnsembleMath.FreshMemory(productError.Segment, out var peCopy);
            EnsembleMath.For(outputs, threads, 3L * outputs * rows, (first, last) => {
                var ev = e.Span;
                var zv = z.Span;
                var os = outputScale.Span;
                var pev = pe.Span;
                var db = dBias.Span;
                var dos = dOutputScale.Span;
                for (var c = first; c < last; c++) {
                    for (var m = 0; m < k; m++) {
                        var from = ev.Slice(c * rows + m * n, n);
                        var at = sideBySide ? (m * outputs + c) * n : c * rows + m * n;
                        db[c * k + m] = EnsembleMath.Sum(from);
                        dos[c * k + m] = EnsembleMath.Dot(from, zv.Slice(at, n));
                        EnsembleMath.Multiply(from, os[c * k + m], pev.Slice(at, n));
                    }
                }
            });
            TransformerMath.Store(productError.Segment, peCopy);

            IMatrix<float> weightError;
            IMatrix<float>? ret = null;
            if (sideBySide) {
                // the (unscaled) input times that error, input by member and output: times the member's input scales it is the
                // member's share of the shared weight's error, and its sum over the outputs times the weight the input scales' error
                weightError = lap.CreateMatrix(_inputSize, _outputSize, true);
                var dWeight = EnsembleMath.FreshMemory(weightError.Segment, out var dWeightCopy);
                using (var slope = input.TransposeThisAndMultiply(productError)) {
                    var g = EnsembleMath.ReadMemory(slope.Segment);
                    // each member's input scales side by side, read once
                    var scales = new float[k * inputs];
                    var sv = inputScale.Span;
                    for (var m = 0; m < k; m++) {
                        for (var j = 0; j < inputs; j++)
                            scales[m * inputs + j] = sv[j * k + m];
                    }
                    // the shared weight's error, output columns on the threads: a column's members' shares added in member order
                    EnsembleMath.For(outputs, threads, (long)outputs * k * inputs, (first, last) => {
                        var gv = g.Span;
                        var dw = dWeight.Span;
                        for (var c = first; c < last; c++) {
                            var into = dw.Slice(c * inputs, inputs);
                            for (var m = 0; m < k; m++)
                                EnsembleMath.AddProduct(gv.Slice((m * outputs + c) * inputs, inputs), scales.AsSpan(m * inputs, inputs), into);
                        }
                    });
                    // the input scales' error, members on the threads: a member's sum over the outputs in output order
                    EnsembleMath.For(k, threads, (long)k * outputs * inputs, (first, last) => {
                        var gv = g.Span;
                        var wv = weight.Span;
                        var dis = dInputScale.Span;
                        var slopes = new float[inputs];
                        for (var m = first; m < last; m++) {
                            Array.Clear(slopes);
                            for (var c = 0; c < outputs; c++)
                                EnsembleMath.AddProduct(gv.Slice((m * outputs + c) * inputs, inputs), wv.Slice(c * inputs, inputs), slopes);
                            for (var j = 0; j < inputs; j++)
                                dis[j * k + m] = slopes[j];
                        }
                    });
                }
                TransformerMath.Store(weightError.Segment, dWeightCopy);

                // the error of the shared rows: the sum of the members', which the product over the members' weights makes
                if (inputErrorNeeded) {
                    using var weights = MembersWeights(lap);
                    ret = productError.TransposeAndMultiply(weights);
                }
            }
            else {
                weightError = pass.Scaled!.TransposeThisAndMultiply(productError);

                // the error of the scaled rows: times the rows themselves, summed over a member's rows, it is the member's input
                // scales' error; times the member's input scales it is the error of the rows - the member's own rows, or for a
                // shared input every member's into the same rows
                var scaledError = productError.TransposeAndMultiply(_weight.Values);
                var inputRows = (int)input.RowCount;
                var x = EnsembleMath.ReadMemory(input.Segment);
                var se = EnsembleMath.EditMemory(scaledError.Segment, out var seCopy);
                float[]? sharedCopy = null;
                IMatrix<float>? sharedError = _sharedInput && inputErrorNeeded ? lap.CreateMatrix(input.RowCount, _inputSize, true) : null;
                var shared = sharedError != null ? EnsembleMath.FreshMemory(sharedError.Segment, out sharedCopy) : default;
                var addShared = sharedError != null;
                // input columns on the threads: a shared row's error added member by member in member order
                EnsembleMath.For(inputs, threads, 2L * inputs * rows, (first, last) => {
                    var sev = se.Span;
                    var xv = x.Span;
                    var sv = inputScale.Span;
                    var dis = dInputScale.Span;
                    var sh = shared.Span;
                    for (var j = first; j < last; j++) {
                        for (var m = 0; m < k; m++) {
                            var run = sev.Slice(j * rows + m * n, n);
                            dis[j * k + m] = EnsembleMath.Dot(run, xv.Slice(j * inputRows + (sharedInput ? 0 : m * n), n));
                            if (addShared)
                                EnsembleMath.AddScaled(run, sv[j * k + m], sh.Slice(j * n, n));
                            else if (inputErrorNeeded)
                                EnsembleMath.Multiply(run, sv[j * k + m], run);
                        }
                    }
                });
                if (sharedError != null) {
                    TransformerMath.Store(sharedError.Segment, sharedCopy);
                    ret = sharedError;
                    scaledError.Dispose();
                }
                else if (inputErrorNeeded) {
                    TransformerMath.Store(scaledError.Segment, seCopy);
                    ret = scaledError;
                }
                else
                    scaledError.Dispose();
            }
            TransformerMath.Store(inputScaleError.Segment, dInputScaleCopy);
            TransformerMath.Store(outputScaleError.Segment, dOutputScaleCopy);
            TransformerMath.Store(biasError.Segment, dBiasCopy);

            if (learningContext != null) {
                learningContext.AddError(NodeErrorType.Weight, _weight, weightError);
                learningContext.AddError(NodeErrorType.Weight, _inputScale, inputScaleError);
                learningContext.AddError(NodeErrorType.Weight, _outputScale, outputScaleError);
                learningContext.AddError(NodeErrorType.Weight, _bias, biasError);
            }
            else {
                weightError.Dispose();
                inputScaleError.Dispose();
                outputScaleError.Dispose();
                biasError.Dispose();
            }
            return ret;
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            var inputErrorExpected = context is not Engine.Helper.TrainingGraphSequenceContext training || training.IsInputErrorNeededAfter(source);
            var (output, pass) = Forward(signal.GetMatrix(), context.GetLinearAlgebraProvider(), context.LearningContext != null, inputErrorExpected);
            return (this, signal.ReplaceWith(output), pass == null ? null : () => new Backpropagation(this, pass));
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("BEFF", WriteData(WriteTo));
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write((int)_members);
            writer.Write((int)_inputSize);
            writer.Write((int)_outputSize);
            writer.Write(_sharedInput);
            _weight.Values.WriteTo(writer);
            _inputScale.Values.WriteTo(writer);
            _outputScale.Values.WriteTo(writer);
            _bias.Values.WriteTo(writer);
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            // everything is read (and checked against the sizes that came with it) before anything changes
            var lap = factory.LinearAlgebraProvider;
            var members = (uint)reader.ReadInt32();
            var inputSize = (uint)reader.ReadInt32();
            var outputSize = (uint)reader.ReadInt32();
            var sharedInput = reader.ReadBoolean();
            var weight = EnsembleMath.Read(factory, reader, inputSize, outputSize, "ensemble layer's weight");
            var inputScale = EnsembleMath.Read(factory, reader, members, inputSize, "ensemble layer's input scales");
            var outputScale = EnsembleMath.Read(factory, reader, members, outputSize, "ensemble layer's output scales");
            var bias = EnsembleMath.Read(factory, reader, members, outputSize, "ensemble layer's bias");

            // a node made from a saved graph has no matrices yet
            // ReSharper disable once ConditionIsAlwaysTrueOrFalse
            if (_weight == null) {
                _members = members;
                _inputSize = inputSize;
                _outputSize = outputSize;
                _sharedInput = sharedInput;
                SetParts(factory, weight.Create(lap), inputScale.Create(lap), outputScale.Create(lap), bias.Create(lap));
                return;
            }

            // read into an existing layer (LoadParameters): a checkpoint of other sizes is refused and the layer stays as it was
            if (members != _members || inputSize != _inputSize || outputSize != _outputSize || sharedInput != _sharedInput)
                throw new ArgumentException($"The checkpoint's ensemble layer is {members} members, {inputSize} -> {outputSize}{(sharedInput ? ", shared input" : "")}; this layer {_members} members, {_inputSize} -> {_outputSize}{(_sharedInput ? ", shared input" : "")}: nothing was loaded");
            weight.CopyTo(_weight.Values);
            inputScale.CopyTo(_inputScale.Values);
            outputScale.CopyTo(_outputScale.Values);
            bias.CopyTo(_bias.Values);
        }
    }
}
