namespace Llm.Stories.Core.Model;

/// <summary>Shape of the stories model: pre-LayerNorm decoder-only transformer with several blocks,
/// learned positions, tied input and output embeddings and GELU. Sizes only; the parameter count
/// is computed from them by <see cref="StoriesSpec"/>.</summary>
public sealed record StoriesConfig(int Blocks, int DModel, int Heads, int FeedForward, int Context, int Vocab)
{
   /// <summary>The configuration chosen in case 022 (4 blocks, d_model 128, 8 heads of 16,
   /// feed-forward 512, context 128, vocabulary 4,096).</summary>
   public static StoriesConfig Default { get; } = new(4, 128, 8, 512, 128, 4096);

   public int HeadSize => Heads > 0 ? DModel / Heads : 0;

   /// <summary>Every problem with this config, each naming the field. Empty when valid.</summary>
   public IReadOnlyList<string> Problems()
   {
      var problems = new List<string>();
      Positive(problems, nameof(Blocks), Blocks);
      Positive(problems, nameof(DModel), DModel);
      Positive(problems, nameof(Heads), Heads);
      Positive(problems, nameof(FeedForward), FeedForward);
      Positive(problems, nameof(Context), Context);
      Positive(problems, nameof(Vocab), Vocab);

      if (DModel > 0 && Heads > 0 && DModel % Heads != 0)
         problems.Add($"{nameof(DModel)} ({DModel}) must be divisible by {nameof(Heads)} ({Heads}).");

      return problems;
   }

   /// <exception cref="ArgumentException">The config is invalid; the message names every bad field.</exception>
   public void Validate()
   {
      var problems = Problems();
      if (problems.Count > 0)
         throw new ArgumentException("Invalid stories config: " + string.Join(" ", problems));
   }

   private static void Positive(List<string> problems, string name, int value)
   {
      if (value < 1)
         problems.Add($"{name} must be at least 1 (was {value}).");
   }
}
