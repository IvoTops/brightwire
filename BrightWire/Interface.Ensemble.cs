using BrightData;

namespace BrightWire
{
    /// <summary>
    /// How the per-member scales of an ensemble layer start (TabM, https://arxiv.org/abs/2410.24210)
    /// </summary>
    public enum EnsembleScaling
    {
        /// <summary>
        /// Every scale 1: the members start alike in this layer
        /// </summary>
        Ones = 0,

        /// <summary>
        /// Each scale -1 or +1 with equal chance (TabM's first layer on plain inputs)
        /// </summary>
        RandomSigns,

        /// <summary>
        /// Each scale a draw from the standard normal distribution (TabM's first layer on embedded inputs)
        /// </summary>
        Normal
    }

    /// <summary>
    /// A feed forward layer of an ensemble whose members share the weight matrix (BatchEnsemble, https://arxiv.org/abs/2002.06715,
    /// as TabM uses it): member m's result of its rows x is ((x * r_m) W) * s_m + b_m, with a scale for each input (r_m), a scale
    /// for each output (s_m) and a bias (b_m) of its own. The signal holds the members' rows one member after the other: rows
    /// 0..n-1 are member 0's, n..2n-1 member 1's and so on.
    /// </summary>
    public interface IBatchEnsembleFeedForward
    {
        /// <summary>
        /// Number of members
        /// </summary>
        uint Members { get; }

        /// <summary>
        /// Number of incoming connections
        /// </summary>
        uint InputSize { get; }

        /// <summary>
        /// Number of outgoing connections
        /// </summary>
        uint OutputSize { get; }

        /// <summary>
        /// True when every member reads the same rows (the first layer of an ensemble: n rows in, members x n rows out)
        /// </summary>
        bool HasSharedInput { get; }

        /// <summary>
        /// The weight the members share (input size x output size)
        /// </summary>
        IMatrix<float> Weight { get; }

        /// <summary>
        /// Each member's scale of each input (members x input size)
        /// </summary>
        IMatrix<float> InputScale { get; }

        /// <summary>
        /// Each member's scale of each output (members x output size)
        /// </summary>
        IMatrix<float> OutputScale { get; }

        /// <summary>
        /// Each member's bias (members x output size)
        /// </summary>
        IMatrix<float> Bias { get; }
    }

    /// <summary>
    /// A linear layer for each member of an ensemble, nothing shared (TabM's prediction heads): member m's result of its rows x is
    /// x W_m + b_m. The signal holds the members' rows one member after the other.
    /// </summary>
    public interface IEnsembleLinear
    {
        /// <summary>
        /// Number of members
        /// </summary>
        uint Members { get; }

        /// <summary>
        /// Number of incoming connections
        /// </summary>
        uint InputSize { get; }

        /// <summary>
        /// Number of outgoing connections
        /// </summary>
        uint OutputSize { get; }

        /// <summary>
        /// The members' weights side by side (input size x members * output size): member m's are columns m * output size onwards
        /// </summary>
        IMatrix<float> Weight { get; }

        /// <summary>
        /// Each member's bias (members x output size)
        /// </summary>
        IMatrix<float> Bias { get; }
    }

    /// <summary>
    /// The mean of an ensemble's members. While training the members' rows pass unchanged, so each member meets the loss on its
    /// own (the error metric must take the members' rows: <see cref="ExecutionGraph.GraphFactory.ErrorMetricProvider.PerMember"/>);
    /// when the graph is executed the result is the mean of the members' rows: members x n rows in, n rows out.
    /// </summary>
    public interface IEnsembleMean
    {
        /// <summary>
        /// Number of members
        /// </summary>
        uint Members { get; }
    }

    /// <summary>
    /// Piecewise linear embeddings of numeric columns (https://arxiv.org/abs/2203.05556, in the form TabM uses: "version B" of the
    /// authors' package). A column with bins becomes <see cref="EmbeddingSize"/> values:
    ///   value x linear weight + linear bias + sum over the column's bins of (the value's place in the bin) x that bin's weights
    /// where the place is 1 for a bin below the value, 0 for a bin above it and the share of the bin's width that lies below the
    /// value for the bin it is in (below the first bin's edge the place goes under 0, above the last bin's over 1). The bins'
    /// weights start as zeros, so the embedding starts as a linear one. A column without bins is passed on as it is.
    /// </summary>
    public interface IPiecewiseLinearEmbeddings
    {
        /// <summary>
        /// Number of incoming connections (columns)
        /// </summary>
        uint InputSize { get; }

        /// <summary>
        /// Number of outgoing connections: the embedding size for a column with bins, 1 for a column without
        /// </summary>
        uint OutputSize { get; }

        /// <summary>
        /// Number of values a column with bins becomes
        /// </summary>
        uint EmbeddingSize { get; }

        /// <summary>
        /// Each column's bin edges, ascending (a copy), or null for a column that is passed on as it is
        /// </summary>
        float[]?[] Bins { get; }

        /// <summary>
        /// The number of outgoing connections of each column, in the columns' order: what an ensemble's first layer takes as the
        /// chunks of its scales (one draw for all of a column's values)
        /// </summary>
        uint[] FeatureSizes { get; }

        /// <summary>
        /// The linear part's weight of each embedded column (1 x embedded columns * embedding size: column e's at e * embedding size onwards)
        /// </summary>
        IMatrix<float> LinearWeight { get; }

        /// <summary>
        /// The linear part's bias of each embedded column (as <see cref="LinearWeight"/>)
        /// </summary>
        IMatrix<float> LinearBias { get; }

        /// <summary>
        /// The bins' weights (all embedded columns' bins one after the other x embedding size)
        /// </summary>
        IMatrix<float> BinWeight { get; }
    }
}
