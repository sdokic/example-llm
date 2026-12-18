namespace Llm.Stories.Trainer.Benchmark;

/// <summary>Shape of a candidate stories model. Only what the multiply workload and the parameter
/// count need. The count is computed from the shapes, never typed in.</summary>
public sealed record ModelShape(string Name, int Blocks, int DModel, int FeedForward, int Context, int Vocab, int Heads)
{
   public int HeadSize => DModel / Heads;

   /// <summary>Token embedding (tied with the output layer), learned positions, and per block:
   /// two LayerNorms, QKV and output projections with biases, and the two feed-forward layers
   /// with biases; then the final LayerNorm.</summary>
   public long Parameters
   {
      get
      {
         long d = DModel;
         long perBlock = 2 * 2 * d                  // two LayerNorms (scale and shift)
            + (3 * d * d + 3 * d)                   // Q, K, V
            + (d * d + d)                           // attention output
            + (d * FeedForward + FeedForward)       // feed-forward up
            + ((long)FeedForward * d + d);          // feed-forward down
         return (long)Vocab * d + (long)Context * d + Blocks * perBlock + 2 * d;
      }
   }
}

public static class ConfigCandidates
{
   /// <summary>About 0.5M, 1.3M and 3M parameters (see implementation-022.md, decision 6).</summary>
   public static IReadOnlyList<ModelShape> All { get; } =
   [
      new ModelShape("small", Blocks: 2, DModel: 64, FeedForward: 256, Context: 128, Vocab: 2048, Heads: 4),
      new ModelShape("medium", Blocks: 4, DModel: 128, FeedForward: 512, Context: 128, Vocab: 4096, Heads: 8),
      new ModelShape("large", Blocks: 6, DModel: 192, FeedForward: 768, Context: 128, Vocab: 4096, Heads: 12),
   ];
}
