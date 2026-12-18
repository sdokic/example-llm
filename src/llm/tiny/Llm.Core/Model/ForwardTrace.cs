using Llm.Core.Tensors;

namespace Llm.Core.Model;

/// <summary>
/// Every intermediate value of one forward pass, as named, shaped tensors in the order they were computed.
/// Per-head tensors are named <c>block0.attn.head{h}.{q|k|v|scores|masked_scores|weights|output}</c>.
/// </summary>
public sealed class ForwardTrace
{
    private readonly List<KeyValuePair<string, Tensor>> _entries = [];
    private readonly Dictionary<string, Tensor> _byName = [];

    public int[] Tokens { get; internal set; } = [];

    public IReadOnlyList<KeyValuePair<string, Tensor>> Entries => _entries;

    public Tensor this[string name] =>
        _byName.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"No traced tensor named '{name}'.");

    public bool Contains(string name) => _byName.ContainsKey(name);

    internal void Record(string name, Tensor tensor)
    {
        _entries.Add(new(name, tensor));
        _byName[name] = tensor;
    }
}
