using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Helper;

namespace BrightWire.ExecutionGraph.Engine.Helper
{
    /// <summary>
    /// Graph engine execution context
    /// </summary>
    /// <remarks>
    /// Constructor
    /// </remarks>
    /// <param name="graphEngine">Graph engine</param>
    /// <param name="wantInputInExecutionResults">True to save the graph input in the execution results</param>
    public class GraphExecutionContext(IGraphEngine graphEngine, bool wantInputInExecutionResults = false) : IHaveLinearAlgebraProvider<float>, IDisposable
    {
        class AdditionalBatch(MiniBatch batch, IGraphData data, Action<IGraphContext, IGraphData> start, Action<IGraphContext[]> end)
        {
            public MiniBatch Batch { get; } = batch;
            public IGraphData Data { get; } = data;
            public Action<IGraphContext, IGraphData> Start { get; } = start;
            public Action<IGraphContext[]> End { get; } = end;
        }
        // A slot outlives the batch that supplied its matrix. Each lookup takes a
        // separate scoped reference so replacing or clearing a slot is safe.
        sealed class MemorySlot
        {
            readonly LinearAlgebraProvider<float> _provider;
            readonly INumericSegment<float> _segment;
            readonly uint _rows, _columns;

            public MemorySlot(IMatrix<float> matrix)
            {
                _provider = matrix.LinearAlgebraProvider;
                _rows = matrix.RowCount;
                _columns = matrix.ColumnCount;
                _segment = matrix.Segment;
                _segment.AddRef();
            }

            public IMatrix<float> CreateView() => _provider.CreateMatrix(_rows, _columns, _segment);
            public void Release() => _segment.Release();
        }

        readonly ICreateGraphContext _createGraphContext = graphEngine;
        readonly ConcurrentQueue<IGraphOperation> _operationList = new();
        readonly Dictionary<string, MemorySlot> _memory = new();
        readonly ConcurrentDictionary<MiniBatch.Sequence, Action<IGraphContext>> _continuationTable = new();
        readonly ConcurrentStack<AdditionalBatch> _additionalBatches = new();

        /// <inheritdoc />
        public void Dispose()
        {
            lock (_memory) {
                foreach (var slot in _memory.Values)
                    slot.Release();
                _memory.Clear();
            }
        }

        /// <inheritdoc />
        public LinearAlgebraProvider<float> LinearAlgebraProvider { get; } = graphEngine.LinearAlgebraProvider;

        /// <summary>
        /// Adds graph operations to the queue
        /// </summary>
        /// <param name="operations"></param>
        public void Add(IEnumerable<IGraphOperation> operations)
        {
            foreach (var item in operations)
                _operationList.Enqueue(item);
        }

        /// <summary>
        /// Registers a continuation that will be executed after the current sequence has been processed in full
        /// </summary>
        /// <param name="sequence"></param>
        /// <param name="callback"></param>
        public void RegisterContinuation(MiniBatch.Sequence sequence, Action<IGraphContext> callback) => _continuationTable[sequence] = callback;

        /// <summary>
        /// Registers an additional mini batch to execute after the current mini batch has completed
        /// </summary>
        /// <param name="miniBatch">Mini batch to execute</param>
        /// <param name="data">Initial data</param>
        /// <param name="start">Callback when starting the batch</param>
        /// <param name="end">Callback when ending the batch</param>
        public void RegisterAdditionalMiniBatch(MiniBatch miniBatch, IGraphData data, Action<IGraphContext, IGraphData> start, Action<IGraphContext[]> end) => _additionalBatches.Push(new(miniBatch, data, start, end));

        /// <summary>
        /// Drops every pending operation, continuation and additional mini batch: what an epoch broken off left behind, so the next
        /// epoch run with this context does not process it (named memory slots are kept)
        /// </summary>
        internal void ClearPending()
        {
            _operationList.Clear();
            _continuationTable.Clear();
            _additionalBatches.Clear();
        }

        /// <summary>
        /// Count of remaining operations in queue
        /// </summary>
        public int RemainingOperationCount => _operationList.Count;

        /// <summary>
        /// True if there are registered continuations or additional mini batches that still need to execute
        /// </summary>
        public bool HasContinuations => _continuationTable.Any() || _additionalBatches.Any();

        /// <summary>
        /// True if the input to the graph will be stored in the execution results
        /// </summary>
        public bool WantInputInExecutionResults { get; } = wantInputInExecutionResults;

        /// <summary>
        /// A training option, off unless set: true lets a feed forward layer leave out the error for its own input when no node
        /// before it back-propagates (the first layer of a network) and the batch is not sequential. That error is the batch times
        /// the layer's whole input, the largest product of the backward pass, and nothing in the graph uses it: what the network
        /// learns is the same. What is lost is the error at the start of the graph: <see cref="IGraphContext.Backpropagate"/> then
        /// returns null, and <see cref="IGraphContext.ErrorSignal"/> and <see cref="Models.ExecutionResult.Error"/> stay unset. Leave it
        /// off when those are read (the gradient of the error to the graph's input).
        /// </summary>
        public bool SkipInputError { get; set; }

        /// <summary>
        /// Checks if execution should continue from a remaining continuation
        /// </summary>
        /// <param name="context"></param>
        public void Continue(IGraphContext context)
        {
            if(_continuationTable.TryRemove(context.BatchSequence, out var callback))
                callback(context);
        }

        /// <summary>
        /// Executes any additional mini batches
        /// </summary>
        /// <param name="learningContext"></param>
        /// <returns></returns>
        public IEnumerable<(IGraphContext Context, Action<IGraphContext[]> Callback)> ExecuteAdditionalMiniBatch(ILearningContext? learningContext)
        {
            while (_additionalBatches.TryPop(out var item)) {
                MiniBatch.Sequence? prev = null;

                while (item.Batch.GetNextSequence() is { } sequence) {
                    var context = _createGraphContext.Create(this, sequence, learningContext);
                    IGraphData? state;

                    // otherwise take the hidden state of the last encoder
                    if (prev?.GraphContext != null) {
                        var previousState = prev.GraphContext.GetData("hidden-forward");
                        state = previousState.Last().Data;
                    }

                    // otherwise take the context
                    else
                        state = item.Data;

                    item.Start(context, state);
                    yield return (context, item.End);
                    prev = sequence;
                }
            }
        }

        /// <summary>
        /// Checks if a named memory slot is in use
        /// </summary>
        /// <param name="index"></param>
        /// <returns></returns>
        public bool HasMemory(string index)
        {
            lock (_memory) return _memory.ContainsKey(index);
        }

        /// <summary>
        /// Returns a named memory slot
        /// </summary>
        /// <param name="index"></param>
        /// <returns></returns>
        /// <exception cref="Exception"></exception>
        public IMatrix<float> GetMemory(string index)
        {
            lock (_memory) {
                if (_memory.TryGetValue(index, out var slot))
                    return slot.CreateView();
            }
            throw new Exception($"Memory not found: {index}");
        }

        /// <summary>
        /// Pops the next pending graph operation (if any)
        /// </summary>
        /// <returns></returns>
        public IGraphOperation? GetNextOperation()
        {
            if (_operationList.TryDequeue(out var ret))
                return ret;
            return null;
        }

        /// <summary>
        /// Sets a named memory slot
        /// </summary>
        /// <param name="index"></param>
        /// <param name="memory"></param>
        public void SetMemory(string index, IMatrix<float>? memory)
        {
            lock (_memory) {
                if (memory == null) {
                    if (_memory.Remove(index, out var removed))
                        removed.Release();
                    return;
                }
                _memory.TryGetValue(index, out var previous);
                _memory[index] = new MemorySlot(memory);
                previous?.Release();
            }
        }
    }
}
