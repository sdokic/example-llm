namespace Llm.Stories.Core.Model;

/// <summary>One named tensor: its shape, element count and offset in the contiguous parameter array.</summary>
public sealed record TensorSpec(string Name, int[] Shape, int Offset)
{
   public int Count
   {
      get
      {
         var count = 1;
         foreach (var s in Shape)
            count = checked(count * s);
         return count;
      }
   }
}

/// <summary>Stable tensor names. The file order is <see cref="StoriesSpec"/>'s order.</summary>
public static class StoriesNames
{
   public const string TokEmb = "tok_emb";
   public const string PosEmb = "pos_emb";
   public const string LnFGain = "ln_f.gain";
   public const string LnFBias = "ln_f.bias";

   public static string Block(int block, string part) => $"block{block}.{part}";

   public static readonly string[] BlockParts =
   [
      "ln1.gain", "ln1.bias", "attn.wq", "attn.wk", "attn.wv", "attn.wo",
      "ln2.gain", "ln2.bias", "ffn.w1", "ffn.b1", "ffn.w2", "ffn.b2",
   ];
}

/// <summary>The ordered list of tensors for a config, with shapes, counts and offsets. Counts and
/// the total are always computed from the config. Order: <c>tok_emb</c>, <c>pos_emb</c>, then per
/// block <c>ln1.gain ln1.bias attn.wq attn.wk attn.wv attn.wo ln2.gain ln2.bias ffn.w1 ffn.b1 ffn.w2 ffn.b2</c>,
/// then <c>ln_f.gain</c>, <c>ln_f.bias</c>. The output layer reuses <c>tok_emb</c>.</summary>
public sealed class StoriesSpec
{
   private readonly Dictionary<string, TensorSpec> _byName = new(StringComparer.Ordinal);

   public StoriesSpec(StoriesConfig config)
   {
      ArgumentNullException.ThrowIfNull(config);
      config.Validate();
      Config = config;

      var d = config.DModel;
      var tensors = new List<TensorSpec>();
      var offset = 0;

      void Add(string name, params int[] shape)
      {
         var tensor = new TensorSpec(name, shape, offset);
         tensors.Add(tensor);
         _byName.Add(name, tensor);
         offset = checked(offset + tensor.Count);
      }

      Add(StoriesNames.TokEmb, config.Vocab, d);
      Add(StoriesNames.PosEmb, config.Context, d);
      for (var b = 0; b < config.Blocks; b++)
      {
         Add(StoriesNames.Block(b, "ln1.gain"), d);
         Add(StoriesNames.Block(b, "ln1.bias"), d);
         Add(StoriesNames.Block(b, "attn.wq"), d, d);
         Add(StoriesNames.Block(b, "attn.wk"), d, d);
         Add(StoriesNames.Block(b, "attn.wv"), d, d);
         Add(StoriesNames.Block(b, "attn.wo"), d, d);
         Add(StoriesNames.Block(b, "ln2.gain"), d);
         Add(StoriesNames.Block(b, "ln2.bias"), d);
         Add(StoriesNames.Block(b, "ffn.w1"), d, config.FeedForward);
         Add(StoriesNames.Block(b, "ffn.b1"), config.FeedForward);
         Add(StoriesNames.Block(b, "ffn.w2"), config.FeedForward, d);
         Add(StoriesNames.Block(b, "ffn.b2"), d);
      }

      Add(StoriesNames.LnFGain, d);
      Add(StoriesNames.LnFBias, d);

      Tensors = tensors;
      Total = offset;
   }

   public StoriesConfig Config { get; }

   public IReadOnlyList<TensorSpec> Tensors { get; }

   /// <summary>Number of parameters, summed over the tensors.</summary>
   public int Total { get; }

   public TensorSpec Find(string name) =>
      _byName.TryGetValue(name, out var tensor) ? tensor : throw new KeyNotFoundException($"No tensor named '{name}'.");

   public bool Contains(string name) => _byName.ContainsKey(name);
}
