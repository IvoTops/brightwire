using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using BrightData;
using BrightWire.ExecutionGraph.Engine.Helper;
using BrightWire.ExecutionGraph.Node;
using BrightWire.ExecutionGraph.Node.Ensemble;
using BrightWire.ExecutionGraph.Node.Layer;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.ExecutionGraph.GradientDescent
{
    /// <summary>A parameter's deterministic name, semantic role, optimiser group and native matrix shape.</summary>
    /// <param name="Name">Owner name and role, unique in the graph</param>
    /// <param name="Role">What the parameter is (backbone.weight, head.bias, embedding, normalization, dense.weight ...)</param>
    /// <param name="Group">muon, adamw.decay or adamw.no_decay</param>
    /// <param name="Rows">Rows of the parameter (a bias vector: 1)</param>
    /// <param name="Columns">Columns of the parameter</param>
    public sealed record TabMOptimizerParameter(string Name, string Role, string Group, uint Rows, uint Columns)
    {
        /// <summary>Number of values</summary>
        public long Count => (long)Rows * Columns;
    }

    /// <summary>
    /// Optional native Muon / AdamW optimiser for TabM graphs (BatchEnsemble layers, ensemble heads, piecewise linear embeddings,
    /// layer normalisation) and plain feed forward networks. Attach after building the graph; errors are consumed after
    /// backpropagation and clipping. The existing learning-rate schedule multiplies both independent group rates by
    /// LearningRate / its value at attachment. Checkpoints contain parameters, moments, update counts and the learning schedule.
    /// The caller owns data position and RNG state.
    /// A step reads the gradients and writes the parameters in their own memory (no copies on the CPU), checks everything it is
    /// about to write is finite before it writes any of it, and swaps in moments it made in a second buffer a parameter.
    /// </summary>
    public sealed class TabMOptimizer
    {
        /// <summary>The upstream Muon revision the equations follow; part of a checkpoint</summary>
        public const string UpstreamRevision = NativeMuon.UpstreamRevision;
        const string MuonGroup = "muon";
        readonly LearningContext _context;
        readonly List<Parameter> _parameters = [];
        readonly Dictionary<(NodeBase, NodeErrorType), Parameter> _byError = [];
        float _baseLearningRate;

        sealed class Parameter(NodeBase node, NodeErrorType type, ITensor<float> values, TabMOptimizerParameter info, bool decay, bool columnSums)
        {
            public NodeBase Node { get; } = node;
            public NodeErrorType Type { get; } = type;
            public ITensor<float> Values { get; } = values;
            public TabMOptimizerParameter Info { get; } = info;
            public bool Decay { get; } = decay;
            public bool IsMuon => Info.Group == MuonGroup;
            /// <summary>A feed forward layer's bias: its error is the rows' error signal, the gradient its column sums</summary>
            public bool ColumnSums { get; } = columnSums;
            public float[] First = new float[info.Count];
            public float[] Second = info.Group == MuonGroup ? [] : new float[info.Count];
            // the moments a step makes, swapped in when the whole step is good; the column sums of a bias's error
            public float[] NextFirst = new float[info.Count];
            public float[] NextSecond = info.Group == MuonGroup ? [] : new float[info.Count];
            public float[]? Sums;
            public long Step;
        }

        TabMOptimizer(IGraphTrainingEngine engine, TabMOptimizerOptions options, Action<string> log)
        {
            options.Validate();
            Options = options;
            _context = engine.LearningContext as LearningContext ?? throw new NotSupportedException("A native training engine is required");
            _context.EnsureOptimizerBoundary();
            if (_context.TabMOptimizer != null)
                throw new InvalidOperationException("An optimiser is already attached; construct a fresh engine to compare modes");
            _baseLearningRate = _context.LearningRate;
            if (!float.IsFinite(_baseLearningRate) || _baseLearningRate <= 0)
                throw new ArgumentException("Set a positive engine learning rate before attaching the optimiser");

            var seen = new HashSet<NodeBase>();
            var queue = new Queue<NodeBase>();
            queue.Enqueue(engine.Start);
            var names = new HashSet<string>(StringComparer.Ordinal);
            var segments = new HashSet<INumericSegment<float>>(ReferenceEqualityComparer.Instance);
            while (queue.TryDequeue(out var node)) {
                if (!seen.Add(node)) continue;
                var name = node.Name ?? node.GetType().Name + "_" + (seen.Count - 1);
                switch (node) {
                    case BatchEnsembleFeedForward block:
                        AddParts(block, name, [
                            (block.Weight, "weight", true, true),
                            (block.InputScale, "inputScale", false, false),
                            (block.OutputScale, "outputScale", false, false),
                            (block.Bias, "bias", false, false)
                        ]);
                        break;
                    case EnsembleLinear head:
                        AddParts(head, name, [(head.Weight, "weight", false, true), (head.Bias, "bias", false, false)]);
                        break;
                    case PiecewiseLinearEmbeddings embedding:
                        AddParts(embedding, name, [
                            (embedding.LinearWeight, "linearWeight", false, false),
                            (embedding.LinearBias, "linearBias", false, false),
                            (embedding.BinWeight, "binWeight", false, false)
                        ]);
                        break;
                    case LayerNormalisation normalisation:
                        Add(node, NodeErrorType.Weight, normalisation.Gain, name + ".gain", "normalization", false, false);
                        Add(node, NodeErrorType.Bias, normalisation.Bias, name + ".bias", "normalization", false, false);
                        break;
                    case FeedForward layer when node.GetType() == typeof(FeedForward): {
                        // a plain layer: its weight a hidden matrix (Muon) unless it is the network's output layer - no trainable node
                        // after it - which gets AdamW as upstream's heads do; its bias AdamW without decay
                        var isHead = !HasTrainableNodeAfter(layer);
                        Add(node, NodeErrorType.Weight, layer.Weight, name + ".weight", isHead ? "head.weight" : "dense.weight", !isHead, true);
                        Add(node, NodeErrorType.Bias, layer.Bias, name + ".bias", isHead ? "head.bias" : "dense.bias", false, false, columnSums: true);
                        break;
                    }
                    default:
                        // Fail closed on unfamiliar trainable nodes. Do not silently leave a tensor on the old optimiser.
                        if (IsTrainable(node))
                            throw new NotSupportedException($"No TabM parameter-role mapping for {name} ({node.GetType().Name})");
                        break;
                }
                foreach (var child in node.SubNodes) queue.Enqueue(child);
                foreach (var wire in node.Output) queue.Enqueue(wire.SendTo);
            }
            _parameters.Sort((a, b) => StringComparer.Ordinal.Compare(a.Info.Name, b.Info.Name));
            if (_parameters.Count == 0 || (options.Mode == TabMOptimizerMode.Muon && !_parameters.Any(p => p.IsMuon && !_context.AreUpdatesDisabled(p.Node))))
                throw new ArgumentException("No eligible trainable backbone matrices for Muon (both dimensions must exceed one)");
            Parameters = _parameters.Select(p => p.Info).ToList().AsReadOnly();
            foreach (var p in _parameters)
                log($"{p.Info.Group}: {p.Info.Name} role={p.Info.Role} shape={p.Info.Rows}x{p.Info.Columns} count={p.Info.Count} frozen={_context.AreUpdatesDisabled(p.Node)}");
            foreach (var group in Parameters.GroupBy(p => p.Group))
                log($"{group.Key}: {group.Count()} tensors, {group.Sum(p => p.Count)} parameters");
            _context.TabMOptimizer = this;

            void AddParts(INodeWithParts owner, string ownerName, (IMatrix<float> Matrix, string Role, bool Backbone, bool Decay)[] roles)
            {
                var parts = owner.Parts.ToArray();
                if (parts.Length != roles.Length || parts.Any(p => p is not TrainedMatrix))
                    throw new InvalidOperationException($"Incomplete parameter mapping for {ownerName}");
                foreach (var part in parts.Cast<TrainedMatrix>()) {
                    var role = roles.Single(r => ReferenceEquals(r.Matrix, part.Values));
                    var category = owner is PiecewiseLinearEmbeddings ? "embedding" : owner is EnsembleLinear ? "head." + role.Role : "backbone." + role.Role;
                    Add(part, NodeErrorType.Weight, part.Values, ownerName + "." + role.Role, category, role.Backbone, role.Decay);
                }
            }
            void Add(NodeBase node, NodeErrorType type, ITensor<float> values, string name, string role, bool backbone, bool decay, bool columnSums = false)
            {
                var (rows, columns) = values switch {
                    IMatrix<float> matrix => (matrix.RowCount, matrix.ColumnCount),
                    IVector<float> vector => (1u, vector.Size),
                    _ => throw new NotSupportedException($"{name}: a matrix or a vector")
                };
                var muon = options.Mode == TabMOptimizerMode.Muon && backbone && values is IMatrix<float> && rows > 1 && columns > 1;
                var group = muon ? MuonGroup : decay ? "adamw.decay" : "adamw.no_decay";
                if (!names.Add(name) || !segments.Add(values.Segment) || _byError.ContainsKey((node, type)))
                    throw new InvalidOperationException($"Duplicate parameter registration: {name}");
                var parameter = new Parameter(node, type, values, new(name, role, group, rows, columns), decay, columnSums);
                _parameters.Add(parameter);
                _byError.Add((node, type), parameter);
            }
        }

        // a node that trains something of its own: one of the mapped kinds, or any that applies errors
        static bool IsTrainable(NodeBase node) => node is INodeWithParts or LayerNormalisation or FeedForward ||
            node.GetType().GetMethod(nameof(NodeBase.ApplyError))!.DeclaringType != typeof(NodeBase);

        // whether a trainable node follows a node, however far down its wires
        static bool HasTrainableNodeAfter(NodeBase node)
        {
            var seen = new HashSet<NodeBase> { node };
            var stack = new Stack<NodeBase>(node.Output.Select(w => w.SendTo));
            while (stack.TryPop(out var next)) {
                if (!seen.Add(next)) continue;
                if (IsTrainable(next)) return true;
                foreach (var wire in next.Output) stack.Push(wire.SendTo);
            }
            return false;
        }

        /// <summary>The settings it was attached with</summary>
        public TabMOptimizerOptions Options { get; }

        /// <summary>Every parameter it trains, in name order</summary>
        public IReadOnlyList<TabMOptimizerParameter> Parameters { get; }

        /// <summary>Batches whose step was applied</summary>
        public long CompletedSteps { get; private set; }

        /// <summary>The engine's learning rate now / at attachment: what both group rates are multiplied by</summary>
        public float LearningRateMultiplier => _context.LearningRate / _baseLearningRate;

        /// <summary>Attach explicitly to opt in. Logs every parameter and group total; leaving this unattached preserves legacy training.</summary>
        public static TabMOptimizer Attach(IGraphTrainingEngine engine, TabMOptimizerOptions options, Action<string>? log = null)
            => new(engine, options, log ?? Console.WriteLine);

        internal void ValidateUpdates(List<(NodeBase Node, NodeErrorType Type, ITensor<float> Error)> updates)
        {
            foreach (var (node, type, error) in updates) {
                if (!_byError.TryGetValue((node, type), out var p))
                    throw new InvalidOperationException($"An unregistered parameter produced a gradient: {node.Name ?? node.Id}/{type}");
                // a bias of a feed forward layer gets the rows' error signal: any rows, its columns
                if (error is not IMatrix<float> matrix || matrix.ColumnCount != p.Info.Columns || (!p.ColumnSums && matrix.RowCount != p.Info.Rows))
                    throw new InvalidOperationException($"Gradient shape differs for {p.Info.Name}");
                if (!OptimizerKernels.AllFinite(TransformerMath.Read(error.Segment)))
                    throw new ArithmeticException($"Non-finite {p.Info.Name} gradient; no optimiser step was applied");
            }
        }

        internal void ApplyUpdates(List<(NodeBase Node, NodeErrorType Type, ITensor<float> Error)> updates)
        {
            var multiplier = LearningRateMultiplier;
            if (!float.IsFinite(multiplier) || multiplier < 0)
                throw new InvalidOperationException("The learning-rate schedule produced an invalid rate");

            // Prepare the whole step before publishing any parameter or moment, including when arithmetic overflows: the new moments
            // go to each parameter's second buffers, Muon's updates stay in their matrices, and what the step would write is checked
            var pending = new List<(Parameter Parameter, IMatrix<float>? Update, AdamWStep Adam, float Keep, float Rate)>(updates.Count);
            try {
                foreach (var (node, type, error) in updates) {
                    var p = _byError[(node, type)];
                    var gradient = GradientOf(p, error);
                    var values = TransformerMath.Read(p.Values.Segment);
                    if (p.IsMuon) {
                        var lr = Options.MuonLearningRate * multiplier;
                        var keep = 1f - lr * Options.MuonWeightDecay;
                        var update = NativeMuon.Orthogonalise((IMatrix<float>)p.Values, gradient, p.First, p.NextFirst, Options.MuonMomentum, out var scale);
                        pending.Add((p, update, default, keep, lr * scale));
                        if (!OptimizerKernels.StepIsFinite(values, TransformerMath.Read(update.Segment), keep, lr * scale))
                            throw new ArithmeticException($"Non-finite {p.Info.Name} updated values; no optimiser step was applied");
                    }
                    else {
                        var lr = Options.AdamWLearningRate * multiplier;
                        var step = checked(p.Step + 1);
                        var adam = new AdamWStep(Options.AdamWBeta1, Options.AdamWBeta2, (float)(1.0 - Math.Pow(Options.AdamWBeta1, step)), (float)(1.0 - Math.Pow(Options.AdamWBeta2, step)),
                            Options.AdamWEpsilon, 1f - lr * (p.Decay ? Options.AdamWWeightDecay : 0f), lr);
                        if (!OptimizerKernels.AdamWPrepare(gradient, p.First, p.Second, values, p.NextFirst, p.NextSecond, adam))
                            throw new ArithmeticException($"Non-finite {p.Info.Name} moments or updated values; no optimiser step was applied");
                        pending.Add((p, null, adam, 0f, 0f));
                    }
                }

                // commit: every value is written in its own memory, and the moments made are swapped in
                foreach (var (p, update, adam, keep, rate) in pending) {
                    var values = TransformerMath.Edit(p.Values.Segment, out var copy);
                    if (update != null)
                        OptimizerKernels.Step(values, TransformerMath.Read(update.Segment), keep, rate);
                    else {
                        OptimizerKernels.AdamWCommit(values, p.NextFirst, p.NextSecond, adam);
                        (p.Second, p.NextSecond) = (p.NextSecond, p.Second);
                    }
                    TransformerMath.Store(p.Values.Segment, copy);
                    (p.First, p.NextFirst) = (p.NextFirst, p.First);
                    p.Step = checked(p.Step + 1);
                }
                if (pending.Count > 0) ++CompletedSteps;
            }
            finally {
                foreach (var (_, update, _, _, _) in pending)
                    update?.Dispose();
            }
        }

        // the gradient as the optimiser reads it: the error itself (its own memory on the CPU), or a bias's column sums
        ReadOnlySpan<float> GradientOf(Parameter p, ITensor<float> error)
        {
            var values = TransformerMath.Read(error.Segment);
            if (!p.ColumnSums)
                return values;
            var sums = p.Sums ??= new float[p.Info.Count];
            OptimizerKernels.ColumnSums(values, (int)((IMatrix<float>)error).RowCount, sums);
            return sums;
        }

        // Public DTOs make the on-disk schema explicit. Load validates the entire checkpoint before changing live state.

        /// <summary>A parameter's saved state</summary>
        /// <param name="Parameter">Which parameter</param>
        /// <param name="Frozen">Whether its updates were disabled</param>
        /// <param name="Step">Its updates so far</param>
        /// <param name="Values">Its values</param>
        /// <param name="First">Its first moment (Muon: its momentum)</param>
        /// <param name="Second">Its second moment (Muon: none)</param>
        public sealed record ParameterState(TabMOptimizerParameter Parameter, bool Frozen, long Step, float[] Values, float[] First, float[] Second);

        /// <summary>The learning context's saved state</summary>
        /// <param name="Epoch">The last epoch completed</param>
        /// <param name="LearningRate">The engine's learning rate</param>
        /// <param name="BatchSize">The batch size</param>
        /// <param name="ClippingNorm">The gradient clipping norm</param>
        /// <param name="Schedule">The learning rates scheduled by epoch</param>
        public sealed record TrainingState(uint Epoch, float LearningRate, uint BatchSize, float ClippingNorm, Dictionary<uint, float> Schedule);

        /// <summary>An optimiser checkpoint</summary>
        /// <param name="Version">Format version</param>
        /// <param name="Revision">Upstream revision of the equations</param>
        /// <param name="Options">The optimiser's settings</param>
        /// <param name="BaseLearningRate">The engine's learning rate at attachment</param>
        /// <param name="CompletedSteps">Batches whose step was applied</param>
        /// <param name="Training">The learning context's state</param>
        /// <param name="Parameters">Every parameter's state</param>
        public sealed record Checkpoint(int Version, string Revision, TabMOptimizerOptions Options, float BaseLearningRate, long CompletedSteps, TrainingState Training, ParameterState[] Parameters);

        /// <summary>Save between epochs. Recreate the same graph before loading. Persist data/RNG state separately for stochastic replay.</summary>
        public void SaveCheckpoint(Stream destination)
        {
            _context.EnsureOptimizerBoundary();
            var parameters = _parameters.Select(p => new ParameterState(p.Info, _context.AreUpdatesDisabled(p.Node), p.Step, p.Values.Segment.ToNewArray(), p.First, p.Second)).ToArray();
            JsonSerializer.Serialize(destination, new Checkpoint(1, UpstreamRevision, Options, _baseLearningRate, CompletedSteps, _context.CaptureOptimizerTrainingState(), parameters));
        }

        /// <summary>Restore weights, optimiser moments/counters and learning schedule, rejecting incompatible group layouts or settings.</summary>
        public void LoadCheckpoint(Stream source)
        {
            _context.EnsureOptimizerBoundary();
            var saved = JsonSerializer.Deserialize<Checkpoint>(source) ?? throw new InvalidDataException("Empty optimiser checkpoint");
            if (saved.Version != 1 || saved.Revision != UpstreamRevision || saved.Options != Options || saved.Parameters == null || saved.Parameters.Length != _parameters.Count)
                throw new InvalidDataException("Incompatible optimiser version, settings or parameter count");
            if (!float.IsFinite(saved.BaseLearningRate) || saved.BaseLearningRate <= 0 || saved.CompletedSteps < 0 || saved.Training == null)
                throw new InvalidDataException("Invalid optimiser counters or base learning rate");
            LearningContext.ValidateOptimizerTrainingState(saved.Training);
            for (var i = 0; i < _parameters.Count; i++) {
                var p = _parameters[i];
                var state = saved.Parameters[i];
                if (state == null || state.Parameter != p.Info || state.Frozen != _context.AreUpdatesDisabled(p.Node) || state.Step < 0 || state.Step > saved.CompletedSteps ||
                    state.Values?.Length != p.Info.Count || state.First?.Length != p.First.Length || state.Second?.Length != p.Second.Length)
                    throw new InvalidDataException($"Incompatible parameter checkpoint: {p.Info.Name}");
                if (!OptimizerKernels.AllFinite(state.Values) || !OptimizerKernels.AllFinite(state.First) || !OptimizerKernels.AllFinite(state.Second))
                    throw new InvalidDataException($"Non-finite values in the checkpoint of {p.Info.Name}");
                if (state.Second.Any(v => v < 0)) throw new InvalidDataException("Negative second moment");
            }
            for (var i = 0; i < _parameters.Count; i++) {
                var p = _parameters[i];
                var state = saved.Parameters[i];
                p.Values.Segment.CopyFrom(state.Values);
                p.First = state.First;
                p.Second = state.Second;
                p.Step = state.Step;
            }
            _baseLearningRate = saved.BaseLearningRate;
            CompletedSteps = saved.CompletedSteps;
            _context.RestoreOptimizerTrainingState(saved.Training);
        }
    }
}
