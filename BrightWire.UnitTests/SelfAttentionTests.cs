using System;
using System.IO;
using System.Linq;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Node;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// The transformer-style self-attention node (GraphFactory.CreateSelfAttention): the values of a forward and a backward pass,
    /// and who owns the matrices they make. Written before any change to that ownership: what the node hands out - its output,
    /// the error for its input, its four gradients - must hold the same values and stay valid after the pass, and what it makes
    /// for itself must be released.
    /// </summary>
    public class SelfAttentionTests : IDisposable
    {
        /// <summary>
        /// A provider that tells how many of its tensors are alive: a tensor joins its provider's scope when it is made and leaves it
        /// when it is disposed
        /// </summary>
        sealed class CountingProvider(BrightDataContext context) : LinearAlgebraProvider<float>(context)
        {
            public int Live => Scope.Sum(set => set.Count);
        }

        /// <summary>Bit patterns of everything one pass gives</summary>
        sealed record Values(int[] Output, int[] InputError, int[] O, int[] V, int[] Q, int[] K);

        // six rows (the positions that attend to each other) of four values; the node needs its input and attention sizes equal
        const uint Rows = 6, Size = 4;
        readonly BrightDataContext _context = new(null, 0);
        readonly CountingProvider _lap;
        readonly GraphFactory _factory;
        readonly NodeBase _node;
        readonly IMatrix<float> _wq, _wk, _wv, _wo;

        public SelfAttentionTests()
        {
            _lap = new CountingProvider(_context);
            _factory = new GraphFactory(_lap);

            // plain gradient descent: an optimiser has no part in these tests
            _factory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            _node = _factory.CreateSelfAttention(Size, Size);

            // the node's weights, as it saves them
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, true))
                _node.WriteTo(writer);
            stream.Position = 0;
            using var reader = new BinaryReader(stream);
            for (var i = 0; i < 3; i++)
                reader.ReadInt32();
            _wq = _context.ReadMatrixFrom(reader).Create(_lap);
            _wk = _context.ReadMatrixFrom(reader).Create(_lap);
            _wv = _context.ReadMatrixFrom(reader).Create(_lap);
            _wo = _context.ReadMatrixFrom(reader).Create(_lap);
        }

        public void Dispose()
        {
            GC.SuppressFinalize(this);
            _lap.Dispose();
            _context.Dispose();
        }

        static int[] Bits(IMatrix<float> matrix) => Array.ConvertAll(matrix.Segment.ToNewArray(), BitConverter.SingleToInt32Bits);

        IMatrix<float> Random(int seed)
        {
            var random = new Random(seed);
            return _lap.CreateMatrix(Rows, Size, (_, _) => 2f * random.NextSingle() - 1f);
        }

        /// <summary>
        /// The node's forward and backward pass written out, every step into a matrix of its own that is released here:
        /// Q = X Wq, K = X Wk, V = X Wv; weights = softmax of each row of Q K' / sqrt(size); attention = weights V; output = attention Wo
        /// </summary>
        Values WriteOut(IMatrix<float> x, IMatrix<float> error)
        {
            var scale = 1f / (float)Math.Sqrt(Size);
            using var q = x.Multiply(_wq);
            using var k = x.Multiply(_wk);
            using var v = x.Multiply(_wv);
            using var kT = k.Transpose();
            using var scores = q.Multiply(kT);
            scores.MultiplyInPlace(scale);
            var rows = scores.SoftmaxPerRow();
            using var weights = _lap.CreateMatrix((uint)rows.Length, rows[0].Size, (i, j) => rows[i][j]);
            foreach (var row in rows)
                row.Dispose();
            using var attention = weights.Multiply(v);
            using var output = attention.Multiply(_wo);

            // back: the error of the output, through Wo, the attention, the softmax and the three projections
            using var woT = _wo.Transpose();
            using var dAttention = error.Multiply(woT);
            using var dWo = attention.TransposeThisAndMultiply(error);
            using var vT = v.Transpose();
            using var dWeights = dAttention.Multiply(vT);
            using var dV = weights.TransposeThisAndMultiply(dAttention);
            using var weighted = weights.PointwiseMultiply(dWeights);
            using var rowSums = weighted.RowSums();
            dWeights.SubtractRowVector(rowSums.Segment);
            using var dScores = weights.PointwiseMultiply(dWeights);
            dScores.MultiplyInPlace(scale);
            using var dQ = dScores.Multiply(k);
            using var dK = dScores.TransposeThisAndMultiply(q);
            using var wqT = _wq.Transpose();
            using var wkT = _wk.Transpose();
            using var wvT = _wv.Transpose();
            using var fromQ = dQ.Multiply(wqT);
            using var fromK = dK.Multiply(wkT);
            using var fromV = dV.Multiply(wvT);
            using var dInput = fromQ.Clone();
            dInput.AddInPlace(fromK);
            dInput.AddInPlace(fromV);
            return new(Bits(output), Bits(dInput), Bits(dWo), Bits(dV), Bits(dQ), Bits(dK));
        }

        /// <summary>What a pass through the node handed out, still alive</summary>
        sealed class Pass(IMatrix<float> output, IBackpropagate backward, MockLearningContext learningContext, TestingContext context, NodeBase node)
        {
            public IMatrix<float> Output { get; } = output;
            public IBackpropagate Backward { get; } = backward;
            public MockLearningContext LearningContext { get; } = learningContext;
            public IMatrix<float>? InputError { get; private set; }

            public void RunBackward(IMatrix<float> error)
            {
                InputError = Backward.Backward(error.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
            }

            public IMatrix<float> Gradient(NodeErrorType type) => (IMatrix<float>)LearningContext.Errors.Single(e => e.Type == type).Error;

            public Values Read() => new(Bits(Output), Bits(InputError!), Bits(Gradient(NodeErrorType.SelfAttentionO)), Bits(Gradient(NodeErrorType.SelfAttentionV)),
                Bits(Gradient(NodeErrorType.SelfAttentionQ)), Bits(Gradient(NodeErrorType.SelfAttentionK)));

            /// <summary>Releases everything the pass handed out, as the engine does once the updates are applied</summary>
            public void Release()
            {
                Backward.Dispose();
                Output.Dispose();
                InputError?.Dispose();
                foreach (var (_, _, error) in LearningContext.Errors)
                    error.Dispose();
            }
        }

        Pass Forward(IMatrix<float> x, Func<NodeErrorType, int, bool>? onError = null)
        {
            var context = new TestingContext(_lap);
            var learningContext = (MockLearningContext)context.LearningContext;
            learningContext.OnError = onError;
            _node.Forward(x.AsGraphData(), context);
            var (history, backward) = context.Forward.Single();
            return new(history.Data.GetMatrix(), backward, learningContext, context, _node);
        }

        static void ShouldBe(Values actual, Values expected)
        {
            actual.Output.Should().Equal(expected.Output);
            actual.InputError.Should().Equal(expected.InputError);
            actual.O.Should().Equal(expected.O);
            actual.V.Should().Equal(expected.V);
            actual.Q.Should().Equal(expected.Q);
            actual.K.Should().Equal(expected.K);
        }

        [Fact]
        public void APassGivesTheValuesOfItsFormula()
        {
            using var x = Random(1);
            using var error = Random(2);
            var expected = WriteOut(x, error);

            var pass = Forward(x);
            pass.RunBackward(error);

            // one gradient for each of the four weight matrices, in the order the node works them out
            pass.LearningContext.Errors.Select(e => e.Type).Should().Equal(NodeErrorType.SelfAttentionO, NodeErrorType.SelfAttentionV, NodeErrorType.SelfAttentionQ, NodeErrorType.SelfAttentionK);
            pass.LearningContext.Errors.Should().OnlyContain(e => ReferenceEquals(e.Node, _node));
            ShouldBe(pass.Read(), expected);
            pass.Release();
        }

        [Fact]
        public void WhatAPassHandsOutOutlivesItAndTheRestIsReleased()
        {
            var before = _lap.Live;
            var x = Random(3);
            var error = Random(4);
            var expected = WriteOut(x, error);
            _lap.Live.Should().Be(before + 2);

            var pass = Forward(x);
            pass.RunBackward(error);

            // the pass is over: what it worked on and with goes
            pass.Backward.Dispose();
            x.Dispose();
            error.Dispose();

            // six matrices are left - the output, the error for the input and the four gradients - each one whole
            _lap.Live.Should().Be(before + 6);
            var gradients = pass.LearningContext.Errors.Select(e => (IMatrix<float>)e.Error).ToArray();
            var handedOut = gradients.Append(pass.Output).Append(pass.InputError!).ToArray();
            handedOut.Should().OnlyHaveUniqueItems();
            handedOut.Select(m => m.Segment).Should().OnlyHaveUniqueItems();
            handedOut.Should().OnlyContain(m => m.Segment.IsValid);
            ShouldBe(pass.Read(), expected);

            // and each stays whole while the others are released one after another
            for (var i = 0; i < handedOut.Length; i++) {
                handedOut[i].Dispose();
                for (var j = i + 1; j < handedOut.Length; j++)
                    handedOut[j].Segment.IsValid.Should().BeTrue();
            }
            _lap.Live.Should().Be(before);
        }

        [Fact]
        public void EveryPassOnTheNodeGivesTheSameValues()
        {
            var before = _lap.Live;
            using var x = Random(5);
            using var error = Random(6);
            var expected = WriteOut(x, error);

            // nothing a pass releases is needed by the next one
            for (var i = 0; i < 3; i++) {
                var pass = Forward(x);
                pass.RunBackward(error);
                ShouldBe(pass.Read(), expected);
                pass.Release();
                _lap.Live.Should().Be(before + 2);
            }
        }

        [Fact]
        public void GradientsThatAreNotKeptLeaveNothingElseBehind()
        {
            var before = _lap.Live;
            using var x = Random(7);
            using var error = Random(8);
            var expected = WriteOut(x, error);

            // as with a node whose updates are disabled: the context takes none of the four gradients
            var pass = Forward(x, (_, _) => false);
            pass.RunBackward(error);
            pass.LearningContext.Errors.Should().BeEmpty();
            pass.Output.Segment.IsValid.Should().BeTrue();
            pass.InputError!.Segment.IsValid.Should().BeTrue();
            Bits(pass.Output).Should().Equal(expected.Output);
            Bits(pass.InputError).Should().Equal(expected.InputError);
            pass.Release();

            // at most the four gradients nobody took are left (today the node hands over copies, which then wait for the garbage
            // collector; a node that hands over its own matrices has to release the ones that are not taken)
            (_lap.Live - (before + 2)).Should().BeInRange(0, 4);

            // and the node works as before
            var next = Forward(x);
            next.RunBackward(error);
            ShouldBe(next.Read(), expected);
            next.Release();
        }

        [Fact]
        public void AFailureWhileAGradientIsHandedOverLeavesTheNodeUsable()
        {
            var before = _lap.Live;
            using var x = Random(9);
            using var error = Random(10);
            var expected = WriteOut(x, error);

            // the third of the four gradients is refused with an exception
            var pass = Forward(x, (_, count) => count == 2 ? throw new InvalidOperationException("Not taken") : true);
            var backward = () => pass.RunBackward(error);
            backward.Should().Throw<InvalidOperationException>().WithMessage("Not taken");

            // the two that were taken are whole
            pass.LearningContext.Errors.Select(e => e.Type).Should().Equal(NodeErrorType.SelfAttentionO, NodeErrorType.SelfAttentionV);
            Bits(pass.Gradient(NodeErrorType.SelfAttentionO)).Should().Equal(expected.O);
            Bits(pass.Gradient(NodeErrorType.SelfAttentionV)).Should().Equal(expected.V);
            pass.Release();

            // at most two matrices are left behind (today: the refused gradient's copy and one matrix of the pass that is released by
            // hand at its end)
            (_lap.Live - (before + 2)).Should().BeInRange(0, 2);

            // and the node works as before
            var next = Forward(x);
            next.RunBackward(error);
            ShouldBe(next.Read(), expected);
            next.Release();
        }
    }
}
