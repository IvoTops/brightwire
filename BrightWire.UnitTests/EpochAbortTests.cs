using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using BrightData;
using BrightData.Buffer.Vectorisation;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Engine.Helper;
using BrightWire.ExecutionGraph.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// An epoch broken off - a batch that throws, a cancel, a BeforeEpochStarts callback that throws - leaves the learning context
    /// between epochs (the epoch count and learning rate as before it, an optimiser checkpoint allowed) and nothing queued in the
    /// execution context: the next epoch run with the same execution context trains on its own batches only
    /// </summary>
    public class EpochAbortTests
    {
        const int Batches = 3, Rows = 4, Width = 3;
        const float LearningRate = 0.05f;

        /// <summary>Three batches an epoch; counts the batches read and can throw on one of them</summary>
        sealed class CountingSource(LinearAlgebraProvider<float> lap) : IDataSource
        {
            public int Gets { get; set; }
            /// <summary>The read (from 0) that throws, -1 for none</summary>
            public int FailOn { get; set; } = -1;

            public uint InputSize => Width;
            public uint? OutputSize => 1;
            public uint RowCount => Batches * Rows;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            public uint[][] GetSequentialBatches() => Enumerable.Range(0, Batches).Select(b => Enumerable.Range(b * Rows, Rows).Select(i => (uint)i).ToArray()).ToArray();
            public IDataSource CloneWith(IDataTable dataTable) => throw new NotSupportedException();

            public Task<MiniBatch> Get(uint[] rows)
            {
                if (Gets++ == FailOn)
                    throw new InvalidOperationException("a broken batch");
                var input = lap.CreateMatrix((uint)rows.Length, Width, (i, j) => (rows[i] * Width + j) % 7 / 7f);
                var target = lap.CreateMatrix((uint)rows.Length, 1, (i, _) => rows[i] % 2);
                return Task.FromResult(new MiniBatch(rows, this, input.AsGraphData(), target.AsGraphData()));
            }
        }

        sealed class Run : IDisposable
        {
            readonly BrightDataContext _context = new(null, 0);
            public CountingSource Source { get; }
            public IGraphTrainingEngine Engine { get; }
            public GraphExecutionContext Execution { get; }
            public LearningContext Learning => (LearningContext)Engine.LearningContext;

            public Run()
            {
                var graph = _context.CreateGraphFactory();
                Source = new CountingSource(_context.LinearAlgebraProvider);
                Engine = graph.CreateTrainingEngine(Source, graph.ErrorMetric.Quadratic, LearningRate, Rows);
                graph.Connect(Engine).AddFeedForward(4).Add(graph.TanhActivation()).AddFeedForward(1).AddBackpropagation();
                Execution = new GraphExecutionContext(Engine);
            }

            /// <summary>An epoch that must run in full: the batches it read and the progress reports it gave</summary>
            public async Task<(int Gets, int Reports)> TrainInFull()
            {
                Source.Gets = 0;
                Source.FailOn = -1;
                var reports = 0;
                await Engine.Train(Execution, _ => ++reports);
                return (Source.Gets, reports);
            }

            public void Dispose()
            {
                Execution.Dispose();
                _context.Dispose();
            }
        }

        [Fact]
        public async Task AnEpochRetriedAfterABrokenBatchRunsItsOwnBatchesOnly()
        {
            using var run = new Run();
            run.Source.FailOn = 0;
            var broken = () => run.Engine.Train(run.Execution);
            await broken.Should().ThrowAsync<InvalidOperationException>();
            run.Execution.RemainingOperationCount.Should().Be(0, "the broken epoch's other batches are dropped");
            run.Engine.LearningContext.CurrentEpoch.Should().Be(0);

            // the retry: three batches read and three updates, not the two left over as well
            var (gets, reports) = await run.TrainInFull();
            gets.Should().Be(Batches);
            reports.Should().Be(Batches);
            run.Engine.LearningContext.CurrentEpoch.Should().Be(1);
        }

        [Fact]
        public async Task AnEpochCancelledPartWayIsBrokenOffAndTheNextRunsItsOwnBatchesOnly()
        {
            using var run = new Run();
            var ended = 0;
            run.Engine.LearningContext.AfterEpochEnds += _ => ++ended;
            using var cancel = new CancellationTokenSource();
            var reports = 0;
            await run.Engine.Train(run.Execution, _ => {
                if (++reports == 1)
                    cancel.Cancel();
            }, cancel.Token);
            reports.Should().Be(1);
            run.Source.Gets.Should().Be(1, "the cancel is seen before the next batch is taken");
            ended.Should().Be(0, "the epoch did not end");
            run.Engine.LearningContext.CurrentEpoch.Should().Be(0);
            run.Execution.RemainingOperationCount.Should().Be(0);
            run.Learning.EnsureOptimizerBoundary();

            var (gets, fullReports) = await run.TrainInFull();
            gets.Should().Be(Batches);
            fullReports.Should().Be(Batches);
            ended.Should().Be(1);
            run.Engine.LearningContext.CurrentEpoch.Should().Be(1);
        }

        [Fact]
        public async Task AnEpochCancelledAfterItsLastBatchEnds()
        {
            using var run = new Run();
            using var cancel = new CancellationTokenSource();
            var reports = 0;
            await run.Engine.Train(run.Execution, _ => {
                if (++reports == Batches)
                    cancel.Cancel();
            }, cancel.Token);
            reports.Should().Be(Batches);
            run.Engine.LearningContext.CurrentEpoch.Should().Be(1, "every batch was applied: the epoch ended");
        }

        [Fact]
        public async Task ABeforeEpochStartsThatThrowsLeavesTheContextBetweenEpochs()
        {
            using var run = new Run();
            await run.TrainInFull();
            run.Engine.LearningContext.ScheduleLearningRate(2, 0.01f);
            var throwing = true;
            run.Engine.LearningContext.BeforeEpochStarts += context => {
                if (throwing) {
                    context.LearningRate = 99f;
                    throw new InvalidOperationException("a callback that fails");
                }
            };

            var broken = () => run.Engine.Train(run.Execution);
            await broken.Should().ThrowAsync<InvalidOperationException>();
            run.Engine.LearningContext.CurrentEpoch.Should().Be(1);
            run.Engine.LearningContext.LearningRate.Should().Be(LearningRate, "the callback's change is undone with the epoch");
            run.Execution.RemainingOperationCount.Should().Be(0);
            run.Learning.EnsureOptimizerBoundary();

            // and the next epoch is the one that broke, its schedule applied
            throwing = false;
            var (gets, _) = await run.TrainInFull();
            gets.Should().Be(Batches);
            run.Engine.LearningContext.CurrentEpoch.Should().Be(2);
            run.Engine.LearningContext.LearningRate.Should().Be(0.01f);
        }
    }
}
