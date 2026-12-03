using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.IO;
using BrightData;
using BrightWire.ExecutionGraph.GradientDescent;
using BrightWire.ExecutionGraph.Node;

namespace BrightWire.ExecutionGraph.Engine.Helper
{
    /// <summary>
    /// Graph engine learning context
    /// </summary>
    internal class LearningContext : ILearningContext
    {
        class NodeError(NodeBase node, NodeErrorType errorType, ITensor<float> error)
        {
            public NodeBase Node { get; } = node;
            public NodeErrorType ErrorType { get; } = errorType;
            public ITensor<float> Error { get; } = error;
        }

	    readonly Dictionary<uint, float> _learningRateSchedule = new();
        readonly Stack<(IGraphData? Data, Func<IGraphData?, IGraphData?> Callback)> _deferredBackpropagation = new();
        readonly List<NodeError> _nodeError = [];
        readonly HashSet<NodeBase> _updatesDisabled = [];
        readonly Stopwatch _timer = new();

        public LearningContext(GraphFactory graphFactory, IErrorMetric errorMetric)
        {
            GraphFactory = graphFactory;
            ErrorMetric = errorMetric;
            ResetEpoch();
        }

        public GraphFactory GraphFactory { get; }
        public void ResetEpoch()
        {
            CurrentEpoch = 0;
            RowCount = 0;
            _learningRateSchedule.Clear();  
        }

        public IErrorMetric ErrorMetric { get; }
	    public uint RowCount { get; private set; }
	    public uint CurrentEpoch { get; private set; }
	    public float LearningRate { get; set; }
	    //public float BatchLearningRate => LearningRate / BatchSize;
        public uint BatchSize { get; set; }
        public float GradientClippingNorm { get; set; }
        public float LastGradientNorm { get; private set; }
        public uint ClippedBatchCount { get; private set; }
        internal TabMOptimizer? TabMOptimizer { get; set; }
        bool _isEpochActive;
        uint _epochBefore;
        float _learningRateBefore;

        /// <summary>
        /// The rows of the batch whose updates are applied next, told by the training engine (the configured <see cref="BatchSize"/>
        /// is only the largest a batch can be). 0 = not told: the errors' length is then taken as it is, a sum over the rows
        /// </summary>
        internal uint BatchRows { get; set; }
        public long EpochMilliseconds => _timer.ElapsedMilliseconds;
	    public double EpochSeconds => EpochMilliseconds / 1000.0;

        public void AddError(NodeErrorType errorType, NodeBase fromNode, ITensor<float> error)
        {
            if (!AreUpdatesDisabled(fromNode))
                _nodeError.Add(new NodeError(fromNode, errorType, error));
        }

        // a part of another node (the transformer nodes' layers) is frozen with the node it is a part of: checked when the error
        // comes in, so a part the node makes later (a checkpoint read into it) is held too
        internal bool AreUpdatesDisabled(NodeBase node)
        {
            for (NodeBase? next = node; next != null; next = next.Owner) {
                if (_updatesDisabled.Contains(next))
                    return true;
            }
            return false;
        }

        public void ApplyUpdates()
        {
            if(_deferredBackpropagation.Any())
                BackpropagateThroughTime(null);

            if (TabMOptimizer != null) {
                var updates = new List<(NodeBase Node, NodeErrorType Type, ITensor<float> Error)>();
                try {
                    foreach (var group in _nodeError.GroupBy(d => (d.Node, d.ErrorType)))
                        updates.Add((group.Key.Node, group.Key.ErrorType, group.Count() > 1 ? group.Select(d => d.Error).Average(false) : group.Single().Error));
                    TabMOptimizer.ValidateUpdates(updates);
                    if (GradientClippingNorm > 0f)
                        ClipGradient(updates);
                    TabMOptimizer.ApplyUpdates(updates);
                }
                finally {
                    // the errors handed over and the means made of them, each once (also when the step was refused)
                    var disposed = new HashSet<ITensor<float>>(ReferenceEqualityComparer.Instance);
                    foreach (var (_, _, error) in updates)
                        if (disposed.Add(error)) error.Dispose();
                    foreach (var item in _nodeError)
                        if (disposed.Add(item.Error)) item.Error.Dispose();
                    _nodeError.Clear();
                }
                return;
            }
            
            // group on each node and updated combination and apply average error if multiple errors are defined
            if (GradientClippingNorm > 0f) {
                // the whole batch's gradient is judged before any of it is applied, so the errors are gathered first
                var updates = new List<(NodeBase Node, NodeErrorType Type, ITensor<float> Error)>();
                foreach (var group in _nodeError.GroupBy(d => (d.Node, d.ErrorType)))
                    updates.Add((group.Key.Node, group.Key.ErrorType, group.Count() > 1 ? group.Select(d => d.Error).Average(false) : group.Single().Error));
                ClipGradient(updates);
                foreach (var (node, type, tensor) in updates) {
                    using var error = tensor;
                    node.ApplyError(type, error, this);
                }
            }
            else {
                foreach(var group in _nodeError.GroupBy(d => (d.Node, d.ErrorType))) {
                    if(group.Count() > 1) {
                        using var averageError = group.Select(d => d.Error).Average(false);
                        group.Key.Node.ApplyError(group.Key.ErrorType, averageError, this);
                    }else {
                        using var error = group.Single().Error;
                        group.Key.Node.ApplyError(group.Key.ErrorType, error, this);
                    }
                }
            }
            _nodeError.Clear();
        }

        // Gradient norm clipping (GradientClippingNorm), as PyTorch's clip_grad_norm_: the length of all the batch's gradients
        // together - each node says what gradient its error stands for (NodeBase.GradientSquaredNorm) - over the batch's rows;
        // beyond the limit every error is multiplied by limit / (length + 1e-6). A length that is not a number is left alone
        void ClipGradient(List<(NodeBase Node, NodeErrorType Type, ITensor<float> Error)> updates)
        {
            double squares = 0;
            foreach (var (node, type, error) in updates)
                squares += node.GradientSquaredNorm(type, error);
            var norm = Math.Sqrt(squares) / Math.Max(1u, BatchRows);
            LastGradientNorm = (float)norm;
            var coefficient = GradientClippingNorm / (norm + 1e-6);
            if (!(coefficient < 1.0) || !double.IsFinite(norm))
                return;
            ++ClippedBatchCount;
            // a tensor handed over for two updates is one gradient's memory: shortened once
            var shortened = new HashSet<ITensor<float>>(ReferenceEqualityComparer.Instance);
            foreach (var (_, _, error) in updates) {
                if (shortened.Add(error))
                    error.MultiplyInPlace((float)coefficient);
            }
        }

        public void StartEpoch()
        {
            // what AbortEpoch puts back: taken before anything of the epoch runs, so a BeforeEpochStarts that throws is undone too
            _epochBefore = CurrentEpoch;
            _learningRateBefore = LearningRate;
            _isEpochActive = true;
            BeforeEpochStarts?.Invoke(this);
            if (_learningRateSchedule.TryGetValue(++CurrentEpoch, out var newLearningRate)) {
                LearningRate = newLearningRate;
                GraphFactory.Context.UserNotifications?.OnMessage($"Learning rate changed to {newLearningRate}");
            }

            RowCount = 0;
            ClippedBatchCount = 0;
            _timer.Restart();
            _nodeError.Clear();
        }

        public void EndEpoch()
        {
            AfterEpochEnds?.Invoke(this);
            _timer.Stop();
            RowCount = 0;
            _isEpochActive = false;
        }

        /// <summary>
        /// Ends an epoch that was broken off by an exception (a refused optimiser step, a cancel inside a batch): the errors and the
        /// deferred backward steps it left are dropped, the epoch count and the learning rate are put back as they were before it
        /// started (the next epoch is this one again), and the context is between epochs - so an optimiser checkpoint can be saved
        /// or loaded. The batches applied before the one that broke it stay applied. AfterEpochEnds is not raised: the epoch did not end
        /// </summary>
        internal void AbortEpoch()
        {
            CurrentEpoch = _epochBefore;
            LearningRate = _learningRateBefore;
            var disposed = new HashSet<ITensor<float>>(ReferenceEqualityComparer.Instance);
            foreach (var item in _nodeError)
                if (disposed.Add(item.Error)) item.Error.Dispose();
            _nodeError.Clear();
            _deferredBackpropagation.Clear();
            _timer.Stop();
            RowCount = 0;
            BatchRows = 0;
            _isEpochActive = false;
        }

        internal void EnsureOptimizerBoundary()
        {
            if (_isEpochActive || _nodeError.Count != 0 || _deferredBackpropagation.Count != 0)
                throw new InvalidOperationException("Configure or save/load the optimiser between completed epochs, with no pending gradients");
        }

        internal TabMOptimizer.TrainingState CaptureOptimizerTrainingState()
            => new(CurrentEpoch, LearningRate, BatchSize, GradientClippingNorm, new(_learningRateSchedule));

        internal static void ValidateOptimizerTrainingState(TabMOptimizer.TrainingState state)
        {
            if (!float.IsFinite(state.LearningRate) || state.LearningRate < 0 || state.BatchSize == 0 ||
                !float.IsFinite(state.ClippingNorm) || state.ClippingNorm < 0 || state.Schedule == null || state.Schedule.Values.Any(v => !float.IsFinite(v) || v < 0))
                throw new InvalidDataException("Invalid learning schedule in optimiser checkpoint");
        }

        internal void RestoreOptimizerTrainingState(TabMOptimizer.TrainingState state)
        {
            CurrentEpoch = state.Epoch;
            LearningRate = state.LearningRate;
            BatchSize = state.BatchSize;
            GradientClippingNorm = state.ClippingNorm;
            _learningRateSchedule.Clear();
            foreach (var (epoch, rate) in state.Schedule) _learningRateSchedule.Add(epoch, rate);
            LastGradientNorm = 0;
            ClippedBatchCount = 0;
            BatchRows = 0;
        }

        public void SetRowCount(uint rowCount)
        {
            RowCount = rowCount;
        }

        public void DeferBackpropagation(IGraphData? errorSignal, Func<IGraphData?, IGraphData?> update)
        {
            _deferredBackpropagation.Push((errorSignal, update));
        }

        public IGraphData? BackpropagateThroughTime(IGraphData? signalOverride, int maxDepth = Int32.MaxValue)
        {
            int depth = 0;
            IGraphData? lastError = null;
            // TOD: average the error?
            while (_deferredBackpropagation.Count > 0 && depth < maxDepth) {
                var (data, callback) = _deferredBackpropagation.Pop();
                var error = callback(signalOverride ?? data ?? lastError);
                if (error?.HasValue == true)
                    lastError = error;
                ++depth;
            }
            _deferredBackpropagation.Clear();
            return lastError;
        }

        public void ScheduleLearningRate(uint atEpoch, float newLearningRate)
        {
            _learningRateSchedule[atEpoch] = newLearningRate;
        }

        public void EnableNodeUpdates(NodeBase node, bool enableUpdates)
        {
            // a node's parts follow it through their Owner (AddError)
            if (enableUpdates)
                _updatesDisabled.Remove(node);
            else
                _updatesDisabled.Add(node);
        }

        public event Action<ILearningContext>? BeforeEpochStarts;
        public event Action<ILearningContext>? AfterEpochEnds;
    }
}
