using System;
using System.Numerics;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Layer;

namespace BrightWire.ExecutionGraph.Node.Transformer
{
    /// <summary>
    /// What the transformer nodes share: a matrix's values as a span (matrices are column major: row i of column j is at
    /// j * rows + i, so a run of columns is one run of memory), the softmax over the columns of a matrix, and a feed forward
    /// layer's backward step when the layer is a part of another node
    /// </summary>
    internal static class TransformerMath
    {
        /// <summary>
        /// Gives <paramref name="part"/> the id and name of a part of <paramref name="owner"/> - both follow from the owner's, so a
        /// saved and loaded node's parts get back the ids they had - and the owner itself, whose frozen updates then hold for the
        /// part too (also for a part made later, when a checkpoint is read into the node)
        /// </summary>
        public static T Part<T>(T part, NodeBase owner, string what) where T : NodeBase
        {
            part.SetIdentity(owner.Id + "_" + what, owner.Name != null ? owner.Name + "_" + what : null, owner);
            return part;
        }

        /// <summary>
        /// The values of a segment to read: its own memory where it has an array of a piece, a copy otherwise
        /// </summary>
        public static ReadOnlySpan<float> Read(INumericSegment<float> segment)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array != null && stride == 1)
                return array.AsSpan((int)offset, (int)segment.Size);
            return segment.ToNewArray();
        }

        /// <summary>
        /// The values of a segment to change: its own memory where it has an array of a piece, otherwise a copy that
        /// <see cref="Store"/> writes back
        /// </summary>
        public static Span<float> Edit(INumericSegment<float> segment, out float[]? copy)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array != null && stride == 1) {
                copy = null;
                return array.AsSpan((int)offset, (int)segment.Size);
            }
            copy = segment.ToNewArray();
            return copy;
        }

        /// <summary>
        /// Writes back what <see cref="Edit"/> handed out as a copy
        /// </summary>
        public static void Store(INumericSegment<float> segment, float[]? copy)
        {
            if (copy != null)
                segment.CopyFrom(copy);
        }

        /// <summary>
        /// Throws unless the weight and bias of <paramref name="saved"/> (read from a checkpoint) have the shapes of
        /// <paramref name="layer"/>'s; changes nothing
        /// </summary>
        public static void CheckFits(FeedForward layer, FeedForward saved, string what)
        {
            if (saved.Weight.RowCount != layer.Weight.RowCount || saved.Weight.ColumnCount != layer.Weight.ColumnCount || saved.Bias.Size != layer.Bias.Size)
                throw new ArgumentException($"The checkpoint's {what} is {saved.Weight.RowCount} x {saved.Weight.ColumnCount}, this node's {layer.Weight.RowCount} x {layer.Weight.ColumnCount}: nothing was loaded");
        }

        /// <summary>
        /// Copies the weight and bias of <paramref name="saved"/> into <paramref name="layer"/> (after <see cref="CheckFits"/>); the
        /// layer keeps its own matrices and optimisers
        /// </summary>
        public static void TakeValues(FeedForward layer, FeedForward saved)
        {
            saved.Weight.Segment.CopyTo(layer.Weight.Segment);
            saved.Bias.Segment.CopyTo(layer.Bias.Segment);
        }

        /// <summary>
        /// A new matrix of <paramref name="count"/> columns of <paramref name="from"/>, starting at <paramref name="first"/>
        /// </summary>
        public static IMatrix<float> Columns(LinearAlgebraProvider<float> lap, IMatrix<float> from, uint first, uint count)
        {
            if ((ulong)first + count > from.ColumnCount)
                throw new ArgumentException($"Columns {first} to {first + count} of a matrix of {from.ColumnCount}");
            var rows = from.RowCount;
            var ret = lap.CreateMatrix(rows, count, false);
            if (OnDevice(from.Segment, ret.Segment)) {
                // CUDA: copied where it lies, not through the host. A CUDA segment copies as many values as both sides have from
                // their offsets on: the new matrix is exactly the columns wanted
                from.Segment.CopyTo(ret.Segment, first * rows, 0);
            }
            else
                ret.Segment.CopyFrom(Read(from.Segment).Slice((int)(first * rows), (int)(count * rows)));
            return ret;
        }

        /// <summary>
        /// Writes the columns of <paramref name="from"/> into <paramref name="into"/> from its column <paramref name="first"/> on
        /// </summary>
        public static void SetColumns(IMatrix<float> into, uint first, IMatrix<float> from)
        {
            if (from.RowCount != into.RowCount || (ulong)first + from.ColumnCount > into.ColumnCount)
                throw new ArgumentException($"A matrix of {from.RowCount} x {from.ColumnCount} does not fit into one of {into.RowCount} x {into.ColumnCount} from column {first}");
            if (OnDevice(from.Segment, into.Segment)) {
                // CUDA: copied where it lies; all of from fits from the offset on, so all of it is copied
                from.Segment.CopyTo(into.Segment, 0, first * into.RowCount);
            }
            else
                into.Segment.CopyFrom(Read(from.Segment), first * into.RowCount);
        }

        // BrightData.Cuda's CudaTensorSegment.SegmentType (that project is not referenced here)
        const string CudaSegmentType = "cuda";

        // both segments are CUDA memory: a copy between them stays on the device and is bounded by both sides. Any other segment
        // (an array, a wrapper with a stride - whose CopyTo copies all the rest of the source) goes through a span of exactly
        // the values wanted
        static bool OnDevice(INumericSegment<float> from, INumericSegment<float> to) => from.SegmentType == CudaSegmentType && to.SegmentType == CudaSegmentType;

        /// <summary>
        /// Each column of the matrix replaced by the softmax of the column times <paramref name="scale"/>
        /// </summary>
        public static void SoftmaxColumns(IMatrix<float> matrix, float scale)
        {
            var rows = (int)matrix.RowCount;
            var columns = (int)matrix.ColumnCount;
            var values = Edit(matrix.Segment, out var copy);
            for (var c = 0; c < columns; c++)
                TransformerKernels.Softmax(values.Slice(c * rows, rows), scale);
            Store(matrix.Segment, copy);
        }

        /// <summary>
        /// The softmax's backward step, column by column: <paramref name="error"/> holds the error of the softmax's results and
        /// gets the error of the values the softmax was taken of (before they were scaled)
        /// </summary>
        public static void SoftmaxColumnsBackward(IMatrix<float> softmax, IMatrix<float> error, float scale)
        {
            var rows = (int)softmax.RowCount;
            var columns = (int)softmax.ColumnCount;
            var p = Read(softmax.Segment);
            var e = Edit(error.Segment, out var copy);
            for (var c = 0; c < columns; c++)
                TransformerKernels.SoftmaxBackward(p.Slice(c * rows, rows), e.Slice(c * rows, rows), scale);
            Store(error.Segment, copy);
        }

        /// <summary>
        /// The backward step of a feed forward layer that is a part of another node: hands the layer's weight and bias errors to
        /// the learning context - which owns <paramref name="error"/> from then on - and returns the error of the layer's input
        /// </summary>
        /// <param name="layer">The layer</param>
        /// <param name="input">What the layer was given</param>
        /// <param name="error">The error of what the layer made</param>
        /// <param name="learningContext">Learning context</param>
        public static IMatrix<float> Backward(FeedForward layer, IMatrix<float> input, IMatrix<float> error, ILearningContext learningContext)
        {
            var ret = error.TransposeAndMultiply(layer.Weight);
            learningContext.AddError(NodeErrorType.Weight, layer, input.TransposeThisAndMultiply(error));
            learningContext.AddError(NodeErrorType.Bias, layer, error);
            return ret;
        }
    }
}
