using System;
using System.Collections.Generic;
using System.Collections.Concurrent;
using System.Threading;
using System.Linq;
using System.Text;
using System.Xml;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Helper;
using BrightWire.ExecutionGraph.Node;
using BrightWire.Models;

namespace BrightWire.ExecutionGraph.Engine.Helper
{
    class TrainingGraphSequenceContext : SequenceContextBase, IGraphContext
    {
        readonly List<ExecutionHistory> _forward = [];
        readonly Dictionary<NodeBase, ExecutionNode> _nodeExecution = [];

        ConcurrentDictionary<IDisposable, bool>? _owningScope;

        public TrainingGraphSequenceContext(
            ILearningContext? learningContext, 
            GraphExecutionContext executionContext,
            MiniBatch.Sequence batchSequence) : base(batchSequence)
        {
            LearningContext = learningContext;
            ExecutionContext = executionContext;
            if (learningContext != null)
                _owningScope = LinearAlgebraProvider.RegisterScopedResource(this);
            BatchSequence.GraphContext = this;
        }

        public void Dispose()
        {
            var scope = Interlocked.Exchange(ref _owningScope, null);
            if (scope == null) return;
            scope.TryRemove(this, out _);
            foreach (var history in _forward)
                history.Backpropagation?.Dispose();
            _forward.Clear();
            _nodeExecution.Clear();
        }

        public GraphExecutionContext ExecutionContext { get; }
        public ILearningContext? LearningContext { get; }
        public LinearAlgebraProvider<float> LinearAlgebraProvider => ExecutionContext.LinearAlgebraProvider;

        public void AddForwardHistory(NodeBase source, IGraphData data, Func<IBackpropagate>? callback, params NodeBase[] prev)
        {
            var action = new ExecutionHistory(source, data);
            if (callback != null && LearningContext != null)
                action.Backpropagation = callback();
            _forward.Add(action);

            // add the history to the execution node
            if (!_nodeExecution.TryGetValue(source, out var executionNode))
                _nodeExecution.Add(source, executionNode = new ExecutionNode());
            executionNode.Add(action);

            // connect the node to its parents in the graph
            foreach(var item in prev)
                _nodeExecution[item].AddDescendant(executionNode);
        }

        public string AsXml
        {
            get
            {
                var sb = new StringBuilder();
                using (var writer = XmlWriter.Create(sb)) {
                    writer.WriteStartElement("context");
                    var first = _forward.FirstOrDefault();
                    if (first != null) {
                        _nodeExecution[first.Source].WriteTo(writer);
                    }

                    writer.WriteEndElement();
                }

                return sb.ToString();
            }
        }

        public ExecutionNode GetExecutionNode(NodeBase node) => _nodeExecution[node];

        /// <summary>
        /// False when the caller asked for it (<see cref="GraphExecutionContext.SkipInputError"/>, off unless set) and the error a
        /// node would pass back to its input cannot be used by anything in the graph, so the node need not compute it: no node
        /// before it back-propagates (it is the first layer of a network) and the batch is not sequential (a sequential batch, or
        /// one with continuations, hands the error at the start of the graph on as <see cref="ErrorSignal"/>).
        /// In that case <see cref="ErrorSignal"/> is not set.
        /// </summary>
        public bool IsInputErrorNeeded(NodeBase node)
        {
            if (!ExecutionContext.SkipInputError || BatchSequence.MiniBatch.IsSequential || ExecutionContext.HasContinuations)
                return true;
            return !_nodeExecution.TryGetValue(node, out var executionNode) || executionNode.HasBackpropagatingAncestor;
        }

        /// <summary>
        /// <see cref="IsInputErrorNeeded"/> for a node that is in its forward step - not yet in the history itself - told by the
        /// node its signal came from: the error of the node's input will be asked for unless the caller set
        /// <see cref="GraphExecutionContext.SkipInputError"/> and neither that node nor anything before it back-propagates.
        /// A node may lay out its forward pass by this (the answer its backward step then gets from
        /// <see cref="IsInputErrorNeeded"/> is the one that counts).
        /// </summary>
        public bool IsInputErrorNeededAfter(NodeBase? previous)
        {
            if (!ExecutionContext.SkipInputError || BatchSequence.MiniBatch.IsSequential || ExecutionContext.HasContinuations)
                return true;
            return previous == null || !_nodeExecution.TryGetValue(previous, out var executionNode) || executionNode.Backpropagates || executionNode.HasBackpropagatingAncestor;
        }

        public IGraphData? Backpropagate(IGraphData? delta)
        {
            var source = _forward.LastOrDefault()?.Source;
            var curr = _nodeExecution[source ?? throw new ArgumentException("No target node")];
            foreach (var item in curr.Backpropagate(this, delta, curr)) {
                if (item.HasValue) {
#if DEBUG
                    if(ErrorSignal?.HasValue == true && ErrorSignal.GetMatrix() != item.GetMatrix())
                        throw new Exception("Unexpected");
#endif
                    ErrorSignal = item;
                }
            }
            return ErrorSignal;
        }

        public IGraphData? ErrorSignal { get; private set; } = null;
        public IEnumerable<ExecutionResult> Results
        {
            get
            {
                if (Data.HasValue) {
                    var ret = new ExecutionResult(BatchSequence, Data.GetMatrix(), ExecutionContext.WantInputInExecutionResults);
                    if (ErrorSignal != null)
                        ret.Error = ErrorSignal.GetMatrix().AllRowsAsReadOnly(true);
                    yield return ret;
                }
            }
        }

        public void ClearForBackpropagation()
        {
            foreach (var item in _nodeExecution)
                item.Value.ClearForBackpropagation();
        }

        public string Trace()
        {
            var target = BatchSequence.Target;
            var output = Data;
            var error = ErrorSignal;
            var ret = new StringBuilder();

            if (target?.HasValue == true && output.HasValue && error?.HasValue == true) {
                var t = target.GetMatrix().Segment;
                var o = output.GetMatrix().Segment;
                var e = error.GetMatrix().Segment;
                if (t.Size == o.Size && o.Size == e.Size) {
                    for (uint i = 0, len = t.Size; i < len; i++) {
                        ret.AppendLine($"{i}) output: {o[i]}, target: {t[i]}, error: {e[i]}");
                    }
                }
            }

            return ret.ToString();
        }
    }
}
