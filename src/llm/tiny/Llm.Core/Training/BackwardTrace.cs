using Llm.Core.Tensors;

namespace Llm.Core.Training;

/// <summary>
/// The gradient of the mean loss with respect to each named intermediate value of one forward pass. Names and shapes are those of
/// the <see cref="Llm.Core.Model.ForwardTrace"/>; entries are in the order the backward pass produced them (loss first, embeddings last).
/// Each stored tensor is a copy, so later accumulation in the backward pass can never change a recorded value.
/// </summary>
public sealed class BackwardTrace
{
   private readonly List<KeyValuePair<string, Tensor>> _entries = [];
   private readonly Dictionary<string, Tensor> _byName = [];

   public IReadOnlyList<KeyValuePair<string, Tensor>> Entries => _entries;

   public Tensor this[string name] =>
       _byName.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"No recorded gradient named '{name}'.");

   public bool Contains(string name) => _byName.ContainsKey(name);

   internal void Record(string name, Tensor gradient)
   {
      var copy = gradient.Clone();
      _entries.Add(new(name, copy));
      _byName[name] = copy;
   }
}
