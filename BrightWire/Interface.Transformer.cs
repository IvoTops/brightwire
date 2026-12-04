using BrightData;

namespace BrightWire
{
    /// <summary>
    /// Layer normalisation (https://arxiv.org/abs/1607.06450): every row of the signal is brought to mean 0 and deviation 1 over its
    /// own values, then each column is scaled by a trained gain and moved by a trained bias
    /// </summary>
    public interface ILayerNormalisation
    {
        /// <summary>
        /// Number of values in a row
        /// </summary>
        uint Size { get; }

        /// <summary>
        /// Added to a row's variance before the square root
        /// </summary>
        float Epsilon { get; }

        /// <summary>
        /// The gain of each column (1 x size)
        /// </summary>
        IMatrix<float> Gain { get; }

        /// <summary>
        /// The bias of each column (1 x size)
        /// </summary>
        IMatrix<float> Bias { get; }
    }

    /// <summary>
    /// Multi-head scaled dot-product self-attention (https://arxiv.org/abs/1706.03762) over the ROWS of the signal: the rows of a
    /// mini batch are the tokens that attend to each other (the positions of a sequence, the members of a set)
    /// </summary>
    public interface IMultiHeadSelfAttention
    {
        /// <summary>
        /// Number of values in a row, in and out
        /// </summary>
        uint Size { get; }

        /// <summary>
        /// Number of attention heads (each works on size / heads values)
        /// </summary>
        uint Heads { get; }

        /// <summary>
        /// True when every row attends to all rows alike (no queries and keys: each head's result is the mean of the rows' values)
        /// </summary>
        bool IsUniform { get; }

        /// <summary>
        /// The queries' projection (null when the attention is uniform)
        /// </summary>
        IFeedForward? Query { get; }

        /// <summary>
        /// The keys' projection (null when the attention is uniform)
        /// </summary>
        IFeedForward? Key { get; }

        /// <summary>
        /// The values' projection
        /// </summary>
        IFeedForward Value { get; }

        /// <summary>
        /// The projection of the heads' joined results
        /// </summary>
        IFeedForward Output { get; }
    }

    /// <summary>Multi-head attention with separate query and memory sequences at inference.</summary>
    public interface ICrossAttention : IMultiHeadSelfAttention, System.IDisposable
    {
        /// <summary>Project queries from queryRows and keys and values from memoryRows. The caller owns the result.</summary>
        IMatrix<float> Attend(IMatrix<float> queryRows, IMatrix<float> memoryRows);
    }

    /// <summary>
    /// A transformer encoder block over the rows of the signal, each half around a skip connection with the normalisation first:
    /// x + drop out(attention(normalise(x))), then y + drop out(output(relu(hidden(normalise(y)))))
    /// </summary>
    public interface ITransformerEncoder
    {
        /// <summary>
        /// Number of values in a row, in and out
        /// </summary>
        uint Size { get; }

        /// <summary>
        /// Share of each half's result dropped while training (0..1)
        /// </summary>
        float DropOut { get; }

        /// <summary>
        /// The normalisation before the attention
        /// </summary>
        ILayerNormalisation AttentionNormalisation { get; }

        /// <summary>
        /// The attention
        /// </summary>
        IMultiHeadSelfAttention Attention { get; }

        /// <summary>
        /// The normalisation before the feed forward half
        /// </summary>
        ILayerNormalisation FeedForwardNormalisation { get; }

        /// <summary>
        /// The feed forward half's hidden layer (ReLU)
        /// </summary>
        IFeedForward Hidden { get; }

        /// <summary>
        /// The feed forward half's output layer
        /// </summary>
        IFeedForward Output { get; }
    }
}
