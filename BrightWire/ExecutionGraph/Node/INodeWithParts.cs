using System.Collections.Generic;

namespace BrightWire.ExecutionGraph.Node
{
    /// <summary>
    /// A node whose weights live in nodes of its own that are not wired into the graph (the transformer nodes): their errors go to
    /// the learning context under the parts. Each part has the node as its NodeBase.Owner, through which the learning context
    /// holds a part's updates while the node's are stopped (ILearningContext.EnableNodeUpdates)
    /// </summary>
    internal interface INodeWithParts
    {
        /// <summary>
        /// The node's parts that hand errors to the learning context
        /// </summary>
        IEnumerable<NodeBase> Parts { get; }
    }
}
