namespace Llm.Core.Model;

/// <summary>Shape of the model. One place defines every size; parameter counts are computed from it.</summary>
public sealed class ModelConfig
{
   public ModelConfig(int vocabSize, int dModel, int contextLength, int heads, int feedForward)
   {
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dModel);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(contextLength);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(heads);
      ArgumentOutOfRangeException.ThrowIfNegativeOrZero(feedForward);

      if (dModel % heads != 0)
         throw new ArgumentException($"d_model ({dModel}) must be divisible by the number of heads ({heads}).", nameof(heads));

      VocabSize = vocabSize;
      DModel = dModel;
      ContextLength = contextLength;
      Heads = heads;
      FeedForward = feedForward;
   }

   /// <summary>
   /// 28 tokens, d_model 8, context 16, 2 heads of size 4, feed-forward 8 -> 20 -> 8.
   /// </summary>
   public static ModelConfig Default { get; } = new(28, 8, 16, 2, 20);

   public int VocabSize { get; }

   public int DModel { get; }

   public int ContextLength { get; }

   public int Heads { get; }

   public int FeedForward { get; }

   public int HeadSize => DModel / Heads;

   public override bool Equals(object? obj) =>
       obj is ModelConfig o && o.VocabSize == VocabSize && o.DModel == DModel && o.ContextLength == ContextLength
       && o.Heads == Heads && o.FeedForward == FeedForward;

   public override int GetHashCode() => HashCode.Combine(VocabSize, DModel, ContextLength, Heads, FeedForward);
}
