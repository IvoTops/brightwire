using System;
using BrightData;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Node;

namespace BrightWire.UnitTests.Helper
{
    internal class MockLearningContext : ILearningContext
    {
        public double EpochSeconds { get; set; }
        public long EpochMilliseconds { get; set; }
        public uint CurrentEpoch { get; set; }
        public float LearningRate { get; set; }
        public float BatchLearningRate { get; set; }
        public uint BatchSize { get; set; }
        public uint RowCount { get; set; }
        public float GradientClippingNorm { get; set; }
        public float LastGradientNorm { get; set; }
        public uint ClippedBatchCount { get; set; }
        /// <summary>Every error a node handed over, in order: kept, as the engine's own context keeps them until the updates are applied</summary>
        public readonly System.Collections.Generic.List<(NodeErrorType Type, NodeBase Node, ITensor<float> Error)> Errors = [];

        /// <summary>
        /// Asked before an error is kept, with its type and how many came before it. False drops the error, as the engine's own
        /// context drops the errors of a node whose updates are disabled; it may also throw
        /// </summary>
        public Func<NodeErrorType, int, bool>? OnError { get; set; }
        int _errorCount;

        public void AddError(NodeErrorType errorType, NodeBase fromNode, ITensor<float> error)
        {
            if (OnError?.Invoke(errorType, _errorCount++) == false)
                return;
            Errors.Add((errorType, fromNode, error));
        }

        public void ApplyUpdates()
        {
            throw new NotImplementedException();
        }

        public void StartEpoch()
        {
            throw new NotImplementedException();
        }

        public void EndEpoch()
        {
            throw new NotImplementedException();
        }

        public void SetRowCount(uint rowCount)
        {
            throw new NotImplementedException();
        }

        public void DeferBackpropagation(IGraphData? errorSignal, Func<IGraphData?, IGraphData?> update)
        {
            throw new NotImplementedException();
        }

        public IGraphData BackpropagateThroughTime(IGraphData? signal, int maxDepth = 2147483647)
        {
            throw new NotImplementedException();
        }

        public void ScheduleLearningRate(uint atEpoch, float newLearningRate)
        {
            throw new NotImplementedException();
        }

        public void EnableNodeUpdates(NodeBase node, bool enableUpdates)
        {
            throw new NotImplementedException();
        }


#pragma warning disable CS0067 // The event is never used
        public event Action<ILearningContext>? BeforeEpochStarts;
        public event Action<ILearningContext>? AfterEpochEnds;
#pragma warning restore CS0067
        public IErrorMetric ErrorMetric { get; set; } = null!;
        public GraphFactory GraphFactory { get; set; } = null!;
        public void ResetEpoch()
        {
            throw new NotImplementedException();
        }
    }
}
