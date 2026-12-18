namespace Llm.Core.Model;

/// <summary>Optional changes to a forward pass. The default changes nothing.</summary>
public sealed class ForwardOptions
{
    public static ForwardOptions Default { get; } = new();

    /// <summary>
    /// Heads whose output is replaced by zeros before the heads are concatenated. The rest of the model runs unchanged,
    /// so the output projection and the residual connection still run.
    /// </summary>
    public IReadOnlySet<int> AblatedHeads { get; init; } = new HashSet<int>();
}
